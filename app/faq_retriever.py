"""FAQ 语义检索模块。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional, Callable

import numpy as np
import torch
from sentence_transformers import SentenceTransformer, util

from . import config


@lru_cache(maxsize=1)
def _load_encoder() -> SentenceTransformer:
    """加载并缓存语义编码模型。"""
    return SentenceTransformer(config.EMBEDDING_MODEL)


@dataclass
class FAQItem:
    question: str
    answer: str
    language: str
    source: str | None = None
    embedding: Optional[np.ndarray] = None


class FAQRetriever:
    """基于 sentence-transformers 的 FAQ 语义检索。"""

    def __init__(self, data_path: Path | None = None, progress_callback: Callable[[float, str], None] | None = None) -> None:
        config.ensure_directories()
        self.data_path = data_path
        self.progress_callback = progress_callback
        self.encoder = _load_encoder()
        self.items: list[FAQItem] = []
        if data_path:
            self._load_faq()
        else:
            # 尝试从缓存加载 (如果缓存有效)
            if self._is_cache_valid():
                try:
                    print(f"[INFO] 从缓存加载 embeddings: {config.EMBEDDINGS_CACHE_FILE}")
                    # PyTorch 2.6+ 默认 weights_only=True，导致自定义类加载失败
                    # 这里是本地生成的安全文件，可以放心设置 weights_only=False
                    self.items = torch.load(config.EMBEDDINGS_CACHE_FILE, weights_only=False)
                    print(f"[INFO] 已加载 {len(self.items)} 条缓存数据")
                except Exception as e:
                    print(f"[WARNING] 缓存加载失败，重新计算: {e}")
                    self._load_all_faqs()
                    # 保存缓存
                    print(f"[INFO] 保存 embeddings 到缓存: {config.EMBEDDINGS_CACHE_FILE}")
                    torch.save(self.items, config.EMBEDDINGS_CACHE_FILE)
            else:
                print("[INFO] 缓存不存在或已过期，正在重新构建索引...")
                # 合并加载所有可用的 FAQ 文件
                self._load_all_faqs()
                # 保存缓存
                print(f"[INFO] 保存 embeddings 到缓存: {config.EMBEDDINGS_CACHE_FILE}")
                torch.save(self.items, config.EMBEDDINGS_CACHE_FILE)

    def _is_cache_valid(self) -> bool:
        """检查缓存文件是否比所有数据文件都新。"""
        if not config.EMBEDDINGS_CACHE_FILE.exists():
            return False
            
        cache_mtime = config.EMBEDDINGS_CACHE_FILE.stat().st_mtime
        
        # 检查所有配置的数据文件
        data_files = [
            config.XIAOHUANGJI_CORPUS_FILE,
            config.CHINESE_ACADEMIC_FILE,
            config.SQUAD_CORPUS_FILE,
            config.CHINESE_DAILY_CORPUS_FILE,
            config.DAILY_CORPUS_FILE,
            config.MORE_DAILY_DIALOG_FILE,
        ]
        
        for data_file in data_files:
            if data_file.exists():
                if data_file.stat().st_mtime > cache_mtime:
                    print(f"[INFO] 缓存失效: {data_file.name} 更新于缓存")
                    return False
                    
        return True

    def _load_faq(self) -> None:
        """加载单个 FAQ 文件。"""
        if not self.data_path.exists():
            raise FileNotFoundError(f"FAQ 数据文件不存在: {self.data_path}")
        entries: list[dict] = []
        if self.data_path.suffix == ".jsonl":
            with self.data_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        entries.append(json.loads(line))
        else:
            with self.data_path.open("r", encoding="utf-8") as f:
                entries = json.load(f)
        self._process_entries(entries, self.data_path.name)

    def _load_all_faqs(self) -> None:
        """合并加载所有可用的 FAQ 文件（按优先级顺序）。"""
        all_entries: list[dict] = []
        file_sources = []
        
        # 按优先级顺序加载
        faq_files = [
            (config.XIAOHUANGJI_CORPUS_FILE, "xiaohuangji"),
            (config.CHINESE_ACADEMIC_FILE, "chinese_academic"), # 中文学术 (CLUE)
            (config.SQUAD_CORPUS_FILE, "english_academic"),     # 英文学术 (SQuAD)
            (config.CHINESE_DAILY_CORPUS_FILE, "chinese_daily"),
            (config.DAILY_CORPUS_FILE, "daily_dialog"),
            (config.MORE_DAILY_DIALOG_FILE, "more_daily_dialog"),
        ]
        
        for faq_file, source_name in faq_files:
            if faq_file.exists():
                entries = self._read_faq_file(faq_file)
                # 为每个条目添加来源标识
                for entry in entries:
                    entry["source"] = entry.get("source") or source_name
                all_entries.extend(entries)
                file_sources.append(f"{source_name} ({len(entries)}条)")
        
        if not all_entries:
            raise FileNotFoundError("没有找到任何 FAQ 数据文件")
        
        print(f"[INFO] 已加载 {len(all_entries)} 条 FAQ，来源: {', '.join(file_sources)}")
        self._process_entries(all_entries, "merged")

    def _read_faq_file(self, file_path: Path) -> list[dict]:
        """读取单个 FAQ 文件并返回条目列表。"""
        entries: list[dict] = []
        if file_path.suffix == ".jsonl":
            with file_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        entries.append(json.loads(line))
        else:
            with file_path.open("r", encoding="utf-8") as f:
                entries = json.load(f)
        return entries

    def _process_entries(self, entries: list[dict], source_label: str) -> None:
        """处理条目列表，生成嵌入向量并添加到 items。"""
        if not entries:
            return
            
        batch_size = 64
        total = len(entries)
        
        for i in range(0, total, batch_size):
            batch = entries[i : i + batch_size]
            questions = [entry["question"] for entry in batch]
            
            # Encode batch
            embeddings = self.encoder.encode(questions, convert_to_tensor=True, show_progress_bar=False)
            
            for entry, emb in zip(batch, embeddings):
                self.items.append(
                    FAQItem(
                        question=entry["question"],
                        answer=entry["answer"],
                        language=entry.get("language", "zh"),
                        source=entry.get("source", source_label),
                        embedding=emb,
                    )
                )
            
            # Update progress
            if self.progress_callback:
                # Calculate overall progress (simplified, assuming this is the main task)
                # In a real scenario, we might want to know the global total across all files.
                # For now, we'll just report "Processing [source]..."
                progress = min((i + batch_size) / total, 1.0)
                self.progress_callback(progress, f"正在处理 {source_label}: {i + len(batch)}/{total}")

    def retrieve(self, text: str, language: str, top_k: int = 3) -> tuple[dict | None, list[dict]]:
        """返回最佳匹配 FAQ 及分数，并给出候选列表。"""
        if not self.items:
            return None, []
        query_emb = self.encoder.encode(text, convert_to_tensor=True, show_progress_bar=False)
        embeddings = [item.embedding for item in self.items if item.embedding is not None]
        if not embeddings:
            return None, []
        stacked = torch.stack([emb for emb in embeddings])
        scores = util.cos_sim(query_emb, stacked)[0]
        candidates = []
        sorted_indices = torch.argsort(scores, descending=True)
        for idx in sorted_indices[:top_k]:
            item = self.items[int(idx)]
            candidates.append(
                {
                    "question": item.question,
                    "answer": item.answer,
                    "score": float(scores[int(idx)]),
                    "language": item.language,
                    "source": item.source or "custom",
                }
            )
        if not candidates:
            return None, []
        
        # 优先选择语言匹配的候选
        language_matched = [c for c in candidates if c["language"] in {language, "both"}]
        
        # 如果分数很高（>0.9），即使语言不完全匹配也可以使用
        high_score_candidates = [c for c in candidates if c["score"] > 0.9]
        
        # 选择最佳匹配：
        # 1. 优先选择语言匹配且分数>=阈值的
        # 2. 如果没有，选择分数>0.9的（即使语言不匹配）
        # 3. 最后选择分数>=阈值的（放宽语言要求）
        best = None
        if language_matched:
            best_candidate = language_matched[0]
            if best_candidate["score"] >= config.FAQ_SCORE_THRESHOLD:
                best = best_candidate
        elif high_score_candidates:
            # 分数很高时，即使语言不完全匹配也使用
            best = high_score_candidates[0]
        elif candidates[0]["score"] >= config.FAQ_SCORE_THRESHOLD:
            # 如果分数达到阈值，即使语言不完全匹配也使用
            best = candidates[0]
        
        return best, candidates

