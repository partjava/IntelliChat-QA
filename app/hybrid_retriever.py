"""混合检索模块 - 融合 Dense 和 Sparse 检索结果。"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Callable

from .faq_retriever import FAQRetriever
from .bm25_retriever import BM25Retriever


class HybridRetriever:
    """混合检索器,融合语义检索和关键词检索。"""

    def __init__(
        self,
        data_path: Path | None = None,
        progress_callback: Callable[[float, str], None] | None = None,
        dense_weight: float = 0.5,
        sparse_weight: float = 0.5,
        use_reranker: bool = False,
        use_query_rewriter: bool = False,
    ) -> None:
        """
        初始化混合检索器。
        
        Args:
            data_path: 数据路径,如果为 None 则加载所有数据
            progress_callback: 进度回调函数
            dense_weight: Dense 检索权重
            sparse_weight: Sparse 检索权重
            use_reranker: 是否使用 Cross-Encoder 重排序
            use_query_rewriter: 是否使用 Query 改写
        """
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.use_reranker = use_reranker
        self.use_query_rewriter = use_query_rewriter
        
        print("[Hybrid] 初始化 Dense Retriever...")
        self.dense_retriever = FAQRetriever(data_path=data_path, progress_callback=progress_callback)
        
        print("[Hybrid] 初始化 BM25 Retriever...")
        self.bm25_retriever = BM25Retriever(data_path=data_path)
        
        # 延迟加载 reranker 和 query_rewriter (仅当需要时)
        self.reranker = None
        if use_reranker:
            from .reranker import Reranker
            self.reranker = Reranker()
        
        self.query_rewriter = None
        if use_query_rewriter:
            from .query_rewriter import QueryRewriter
            self.query_rewriter = QueryRewriter()

    def retrieve(
        self,
        query: str,
        language: str,
        top_k: int = 10,
        fusion_method: str = "rrf",
    ) -> tuple[dict | None, list[dict]]:
        """
        混合检索。
        
        Args:
            query: 查询文本
            language: 语言
            top_k: 返回前 K 个结果
            fusion_method: 融合方法 ("rrf" 或 "weighted")
            
        Returns:
            (最佳匹配, 候选列表)
        """
        # 0. Query 改写 (如果启用)
        queries = [query]
        if self.use_query_rewriter and self.query_rewriter:
            # 生成改写版本
            rewritten = self.query_rewriter.rewrite(query, num_variants=2)
            # 同义词扩展
            expanded = self.query_rewriter.expand_with_synonyms(query, language)
            # 合并去重
            queries = list(set(rewritten + expanded))
            queries = queries[:3]  # 最多使用 3 个查询变体
        
        # 对每个查询变体进行检索
        all_dense_candidates = []
        all_sparse_candidates = []
        
        for q in queries:
            # 1. Dense 检索
            _, dense_cands = self.dense_retriever.retrieve(q, language, top_k=top_k * 2)
            all_dense_candidates.extend(dense_cands)
            
            # 2. Sparse 检索
            sparse_cands = self.bm25_retriever.retrieve(q, language, top_k=top_k * 2)
            all_sparse_candidates.extend(sparse_cands)
        
        # 3. 融合结果
        if fusion_method == "rrf":
            fused_candidates = self._reciprocal_rank_fusion(all_dense_candidates, all_sparse_candidates, top_k * 2)
        else:
            fused_candidates = self._weighted_fusion(all_dense_candidates, all_sparse_candidates, top_k * 2)
        
        # 4. 重排序 (如果启用)
        if self.use_reranker and self.reranker:
            fused_candidates = self.reranker.rerank(query, fused_candidates, top_k)
        else:
            fused_candidates = fused_candidates[:top_k]
        
        # 5. 返回最佳匹配
        best = fused_candidates[0] if fused_candidates else None
        
        return best, fused_candidates

    def _reciprocal_rank_fusion(
        self,
        dense_results: list[dict],
        sparse_results: list[dict],
        top_k: int,
        k: int = 60,
    ) -> list[dict]:
        """
        Reciprocal Rank Fusion (RRF) 融合策略。
        
        RRF Score = sum(1 / (k + rank_i)) for all rankings
        
        Args:
            dense_results: Dense 检索结果
            sparse_results: Sparse 检索结果
            top_k: 返回前 K 个
            k: RRF 参数,默认 60
            
        Returns:
            融合后的结果列表
        """
        # 构建问题到分数的映射
        scores = {}
        question_to_item = {}
        question_to_original_score = {}  # 保存原始 Dense 分数
        
        # Dense 结果
        for rank, item in enumerate(dense_results, start=1):
            question = item["question"]
            rrf_score = 1.0 / (k + rank)
            scores[question] = scores.get(question, 0) + rrf_score
            if question not in question_to_item:
                question_to_item[question] = item
                # 保存原始的 Dense 分数
                question_to_original_score[question] = item.get("score", 0)
        
        # Sparse 结果
        for rank, item in enumerate(sparse_results, start=1):
            question = item["question"]
            rrf_score = 1.0 / (k + rank)
            scores[question] = scores.get(question, 0) + rrf_score
            if question not in question_to_item:
                question_to_item[question] = item
                question_to_original_score[question] = 0  # Sparse 没有语义分数
        
        # 排序
        sorted_questions = sorted(scores.keys(), key=lambda q: scores[q], reverse=True)[:top_k]
        
        # 构建结果
        results = []
        for question in sorted_questions:
            item = question_to_item[question].copy()
            # 使用原始 Dense 分数而不是 RRF 分数，更直观
            item["score"] = question_to_original_score.get(question, scores[question])
            item["rrf_score"] = scores[question]  # 保留 RRF 分数供参考
            item["fusion_method"] = "rrf"
            results.append(item)
        
        return results

    def _weighted_fusion(
        self,
        dense_results: list[dict],
        sparse_results: list[dict],
        top_k: int,
    ) -> list[dict]:
        """
        加权线性融合策略。
        
        Score = dense_weight * dense_score + sparse_weight * sparse_score
        
        Args:
            dense_results: Dense 检索结果
            sparse_results: Sparse 检索结果
            top_k: 返回前 K 个
            
        Returns:
            融合后的结果列表
        """
        # 归一化分数
        dense_scores = self._normalize_scores([r["score"] for r in dense_results])
        sparse_scores = self._normalize_scores([r["score"] for r in sparse_results])
        
        # 构建问题到分数的映射
        scores = {}
        question_to_item = {}
        
        # Dense 结果
        for item, norm_score in zip(dense_results, dense_scores):
            question = item["question"]
            scores[question] = scores.get(question, 0) + self.dense_weight * norm_score
            if question not in question_to_item:
                question_to_item[question] = item
        
        # Sparse 结果
        for item, norm_score in zip(sparse_results, sparse_scores):
            question = item["question"]
            scores[question] = scores.get(question, 0) + self.sparse_weight * norm_score
            if question not in question_to_item:
                question_to_item[question] = item
        
        # 排序
        sorted_questions = sorted(scores.keys(), key=lambda q: scores[q], reverse=True)[:top_k]
        
        # 构建结果
        results = []
        for question in sorted_questions:
            item = question_to_item[question].copy()
            item["score"] = scores[question]
            item["fusion_method"] = "weighted"
            results.append(item)
        
        return results

    def _normalize_scores(self, scores: list[float]) -> list[float]:
        """Min-Max 归一化。"""
        if not scores:
            return []
        min_score = min(scores)
        max_score = max(scores)
        if max_score == min_score:
            return [1.0] * len(scores)
        return [(s - min_score) / (max_score - min_score) for s in scores]
