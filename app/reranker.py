"""Cross-Encoder 重排序模块。"""

from __future__ import annotations

from functools import lru_cache

from sentence_transformers import CrossEncoder


@lru_cache(maxsize=1)
def _load_cross_encoder() -> CrossEncoder:
    """加载并缓存 Cross-Encoder 模型。"""
    print("[Reranker] 正在加载 Cross-Encoder 模型...")
    # 使用微软的 MiniLM Cross-Encoder (针对 MS MARCO 优化)
    model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-12-v2")
    print("[Reranker] Cross-Encoder 加载完成")
    return model


class Reranker:
    """基于 Cross-Encoder 的重排序器。"""

    def __init__(self) -> None:
        self.model = _load_cross_encoder()

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        top_k: int = 10,
    ) -> list[dict]:
        """
        对候选结果进行重排序。
        
        Args:
            query: 查询文本
            candidates: 候选列表 (包含 question, answer 等字段)
            top_k: 返回前 K 个结果
            
        Returns:
            重排序后的候选列表
        """
        if not candidates:
            return []
        
        # 构建 (query, document) 对
        pairs = [(query, candidate["question"]) for candidate in candidates]
        
        # Cross-Encoder 打分
        scores = self.model.predict(pairs)
        
        # 按分数排序
        scored_candidates = []
        for candidate, score in zip(candidates, scores):
            new_candidate = candidate.copy()
            new_candidate["rerank_score"] = float(score)
            new_candidate["original_score"] = candidate.get("score", 0.0)
            scored_candidates.append(new_candidate)
        
        # 按 rerank_score 降序排序
        scored_candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
        
        return scored_candidates[:top_k]
