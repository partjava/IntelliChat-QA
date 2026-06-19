"""BM25 稀疏检索模块。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import jieba
from rank_bm25 import BM25Okapi

from . import config


class BM25Retriever:
    """基于 BM25 的关键词检索。"""

    def __init__(self, data_path: Path | None = None) -> None:
        self.data_path = data_path
        self.items: list[dict] = []
        self.tokenized_corpus: list[list[str]] = []
        self.bm25: Optional[BM25Okapi] = None
        
        if data_path:
            self._load_single_file()
        else:
            self._load_all_files()
        
        # 构建 BM25 索引
        if self.items:
            self._build_index()

    def _load_single_file(self) -> None:
        """加载单个文件。"""
        if not self.data_path.exists():
            raise FileNotFoundError(f"数据文件不存在: {self.data_path}")
        
        entries = self._read_file(self.data_path)
        self.items.extend(entries)

    def _load_all_files(self) -> None:
        """加载所有语料库文件。"""
        faq_files = [
            config.XIAOHUANGJI_CORPUS_FILE,
            config.CHINESE_ACADEMIC_FILE,
            config.SQUAD_CORPUS_FILE,
            config.CHINESE_DAILY_CORPUS_FILE,
            config.DAILY_CORPUS_FILE,
            config.MORE_DAILY_DIALOG_FILE,
        ]
        
        for faq_file in faq_files:
            if faq_file.exists():
                entries = self._read_file(faq_file)
                self.items.extend(entries)
        
        if not self.items:
            raise FileNotFoundError("没有找到任何数据文件")
        
        print(f"[BM25] 已加载 {len(self.items)} 条数据")

    def _read_file(self, file_path: Path) -> list[dict]:
        """读取 JSONL 或 JSON 文件。"""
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

    def _tokenize(self, text: str, language: str) -> list[str]:
        """分词。"""
        if language == "zh":
            return list(jieba.cut(text))
        else:
            # 英文简单按空格分词
            return text.lower().split()

    def _build_index(self) -> None:
        """构建 BM25 索引。"""
        print("[BM25] 正在构建索引...")
        for item in self.items:
            question = item["question"]
            language = item.get("language", "zh")
            tokens = self._tokenize(question, language)
            self.tokenized_corpus.append(tokens)
        
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        print(f"[BM25] 索引构建完成,共 {len(self.tokenized_corpus)} 条")

    def retrieve(self, query: str, language: str, top_k: int = 10) -> list[dict]:
        """
        检索最相关的文档。
        
        Args:
            query: 查询文本
            language: 语言 (zh/en)
            top_k: 返回前 K 个结果
            
        Returns:
            包含 question, answer, score, source 的字典列表
        """
        if not self.bm25:
            return []
        
        # 分词
        query_tokens = self._tokenize(query, language)
        
        # BM25 打分
        scores = self.bm25.get_scores(query_tokens)
        
        # 获取 Top-K
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        
        results = []
        for idx in top_indices:
            item = self.items[idx]
            results.append({
                "question": item["question"],
                "answer": item["answer"],
                "score": float(scores[idx]),
                "language": item.get("language", "zh"),
                "source": item.get("source", "unknown"),
            })
        
        return results
