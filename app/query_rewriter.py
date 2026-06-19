"""Query 改写与扩展模块。"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

from transformers import T5Tokenizer, T5ForConditionalGeneration
import torch


@lru_cache(maxsize=1)
def _load_t5_model() -> tuple[T5Tokenizer, T5ForConditionalGeneration]:
    """加载并缓存 T5 模型。"""
    print("[QueryRewriter] 正在加载 T5 模型...")
    # 使用 Google 的 T5-small 模型 (轻量级)
    model_name = "t5-small"
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name)
    
    # 如果有 GPU,使用 GPU
    if torch.cuda.is_available():
        model = model.cuda()
    
    print("[QueryRewriter] T5 模型加载完成")
    return tokenizer, model


class QueryRewriter:
    """基于 T5 的 Query 改写器。"""

    def __init__(self) -> None:
        self.tokenizer, self.model = _load_t5_model()

    def rewrite(self, query: str, num_variants: int = 3) -> list[str]:
        """
        生成 Query 的改写版本。
        
        Args:
            query: 原始查询
            num_variants: 生成的变体数量
            
        Returns:
            改写后的查询列表 (包含原始查询)
        """
        # 构建 T5 的输入格式
        # 使用 "paraphrase" 任务前缀
        input_text = f"paraphrase: {query}"
        
        # Tokenize
        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            max_length=128,
            truncation=True
        )
        
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}
        
        # 生成多个变体
        outputs = self.model.generate(
            **inputs,
            max_length=128,
            num_return_sequences=num_variants,
            num_beams=num_variants * 2,
            temperature=0.7,
            do_sample=True,
            top_k=50,
            top_p=0.95,
        )
        
        # 解码
        variants = []
        for output in outputs:
            decoded = self.tokenizer.decode(output, skip_special_tokens=True)
            if decoded and decoded != query:
                variants.append(decoded)
        
        # 确保原始查询在列表中
        return [query] + variants[:num_variants - 1]

    def expand_with_synonyms(self, query: str, language: str = "zh") -> list[str]:
        """
        使用同义词扩展查询。
        
        Args:
            query: 原始查询
            language: 语言 (zh/en)
            
        Returns:
            扩展后的查询列表
        """
        # 简化版: 使用一些常见的同义词替换
        # 在实际应用中,可以使用 WordNet (英文) 或同义词词林 (中文)
        
        synonyms_zh = {
            "食堂": ["餐厅", "饭堂", "canteen"],
            "宿舍": ["寝室", "dormitory", "宿舍楼"],
            "图书馆": ["library", "阅览室"],
            "教室": ["classroom", "课室"],
            "老师": ["教师", "teacher", "导师"],
            "学生": ["student", "同学"],
            "考试": ["exam", "测验"],
            "作业": ["homework", "assignment"],
        }
        
        synonyms_en = {
            "canteen": ["cafeteria", "dining hall", "食堂"],
            "dormitory": ["dorm", "residence", "宿舍"],
            "library": ["图书馆"],
            "classroom": ["教室"],
            "teacher": ["instructor", "professor", "老师"],
            "student": ["学生"],
            "exam": ["test", "考试"],
            "homework": ["assignment", "作业"],
        }
        
        expanded = [query]
        synonyms = synonyms_zh if language == "zh" else synonyms_en
        
        for word, syns in synonyms.items():
            if word in query.lower():
                for syn in syns:
                    expanded_query = query.replace(word, syn)
                    if expanded_query != query:
                        expanded.append(expanded_query)
        
        return list(set(expanded))  # 去重
