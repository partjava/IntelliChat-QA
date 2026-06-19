"""评估指标计算模块 - MRR, NDCG, Recall@K。"""

from __future__ import annotations

import math
from typing import List, Dict, Any


def calculate_mrr(results: List[Dict[str, Any]], relevant_ids: set[str]) -> float:
    """
    计算 Mean Reciprocal Rank (MRR)。
    
    Args:
        results: 检索结果列表，每个结果包含 'question' 字段
        relevant_ids: 相关文档的 ID 集合
        
    Returns:
        MRR 分数 (0-1)
    """
    for rank, result in enumerate(results, start=1):
        if result.get("question") in relevant_ids:
            return 1.0 / rank
    return 0.0


def calculate_ndcg(results: List[Dict[str, Any]], relevance_scores: Dict[str, float], k: int = 10) -> float:
    """
    计算 Normalized Discounted Cumulative Gain (NDCG@K)。
    
    Args:
        results: 检索结果列表
        relevance_scores: 文档 ID 到相关性分数的映射 (0-3)
        k: 计算前 K 个结果
        
    Returns:
        NDCG@K 分数 (0-1)
    """
    # DCG (Discounted Cumulative Gain)
    dcg = 0.0
    for i, result in enumerate(results[:k], start=1):
        rel = relevance_scores.get(result.get("question"), 0.0)
        dcg += (2 ** rel - 1) / math.log2(i + 1)
    
    # IDCG (Ideal DCG)
    ideal_rels = sorted(relevance_scores.values(), reverse=True)[:k]
    idcg = 0.0
    for i, rel in enumerate(ideal_rels, start=1):
        idcg += (2 ** rel - 1) / math.log2(i + 1)
    
    # NDCG
    if idcg == 0:
        return 0.0
    return dcg / idcg


def calculate_recall_at_k(results: List[Dict[str, Any]], relevant_ids: set[str], k: int = 10) -> float:
    """
    计算 Recall@K。
    
    Args:
        results: 检索结果列表
        relevant_ids: 相关文档的 ID 集合
        k: 计算前 K 个结果
        
    Returns:
        Recall@K 分数 (0-1)
    """
    if not relevant_ids:
        return 0.0
    
    retrieved_relevant = 0
    for result in results[:k]:
        if result.get("question") in relevant_ids:
            retrieved_relevant += 1
    
    return retrieved_relevant / len(relevant_ids)


def calculate_precision_at_k(results: List[Dict[str, Any]], relevant_ids: set[str], k: int = 10) -> float:
    """
    计算 Precision@K。
    
    Args:
        results: 检索结果列表
        relevant_ids: 相关文档的 ID 集合
        k: 计算前 K 个结果
        
    Returns:
        Precision@K 分数 (0-1)
    """
    if k == 0:
        return 0.0
    
    retrieved_relevant = 0
    for result in results[:k]:
        if result.get("question") in relevant_ids:
            retrieved_relevant += 1
    
    return retrieved_relevant / k


class MetricsCalculator:
    """评估指标计算器。"""
    
    def __init__(self):
        self.query_results = []
    
    def add_query_result(
        self,
        query: str,
        results: List[Dict[str, Any]],
        relevant_ids: set[str],
        relevance_scores: Dict[str, float] = None
    ):
        """
        添加一个查询的结果。
        
        Args:
            query: 查询文本
            results: 检索结果
            relevant_ids: 相关文档 ID
            relevance_scores: 相关性分数 (可选)
        """
        self.query_results.append({
            "query": query,
            "results": results,
            "relevant_ids": relevant_ids,
            "relevance_scores": relevance_scores or {}
        })
    
    def calculate_all_metrics(self, k: int = 10) -> Dict[str, float]:
        """
        计算所有查询的平均指标。
        
        Args:
            k: 计算前 K 个结果
            
        Returns:
            包含各项指标的字典
        """
        if not self.query_results:
            return {}
        
        mrr_scores = []
        ndcg_scores = []
        recall_scores = []
        precision_scores = []
        
        for qr in self.query_results:
            results = qr["results"]
            relevant_ids = qr["relevant_ids"]
            relevance_scores = qr["relevance_scores"]
            
            mrr_scores.append(calculate_mrr(results, relevant_ids))
            ndcg_scores.append(calculate_ndcg(results, relevance_scores, k))
            recall_scores.append(calculate_recall_at_k(results, relevant_ids, k))
            precision_scores.append(calculate_precision_at_k(results, relevant_ids, k))
        
        return {
            f"MRR": sum(mrr_scores) / len(mrr_scores),
            f"NDCG@{k}": sum(ndcg_scores) / len(ndcg_scores),
            f"Recall@{k}": sum(recall_scores) / len(recall_scores),
            f"Precision@{k}": sum(precision_scores) / len(precision_scores),
        }
    
    def reset(self):
        """重置所有结果。"""
        self.query_results = []
