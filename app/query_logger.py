"""查询日志记录模块。"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List


class QueryLogger:
    """查询日志记录器。"""
    
    def __init__(self, log_file: Path | None = None):
        """
        初始化日志记录器。
        
        Args:
            log_file: 日志文件路径，如果为 None 则使用默认路径
        """
        if log_file is None:
            from . import config
            log_file = config.DATA_DIR / "query_logs.jsonl"
        
        self.log_file = log_file
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
    
    def log_query(
        self,
        query: str,
        language: str,
        retrieval_mode: str,
        results: List[Dict[str, Any]],
        best_match: Dict[str, Any] | None,
        response_time: float,
        use_reranker: bool = False,
        use_query_rewriter: bool = False,
    ):
        """
        记录一次查询。
        
        Args:
            query: 查询文本
            language: 语言
            retrieval_mode: 检索模式
            results: 检索结果
            best_match: 最佳匹配
            response_time: 响应时间 (秒)
            use_reranker: 是否使用重排序
            use_query_rewriter: 是否使用 Query 改写
        """
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "language": language,
            "retrieval_mode": retrieval_mode,
            "use_reranker": use_reranker,
            "use_query_rewriter": use_query_rewriter,
            "num_results": len(results),
            "best_match_score": best_match.get("score") if best_match else None,
            "best_match_source": best_match.get("source") if best_match else None,
            "response_time": response_time,
        }
        
        # 追加到日志文件
        with self.log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
    
    def get_logs(self, limit: int = 100) -> List[Dict[str, Any]]:
        """
        读取最近的日志。
        
        Args:
            limit: 返回的日志数量
            
        Returns:
            日志列表
        """
        if not self.log_file.exists():
            return []
        
        logs = []
        with self.log_file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    logs.append(json.loads(line))
        
        return logs[-limit:]
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取统计信息。
        
        Returns:
            统计信息字典
        """
        logs = self.get_logs(limit=1000)
        
        if not logs:
            return {}
        
        total_queries = len(logs)
        avg_response_time = sum(log["response_time"] for log in logs) / total_queries
        
        # 按检索模式统计
        mode_counts = {}
        for log in logs:
            mode = log["retrieval_mode"]
            mode_counts[mode] = mode_counts.get(mode, 0) + 1
        
        # 按语言统计
        lang_counts = {}
        for log in logs:
            lang = log["language"]
            lang_counts[lang] = lang_counts.get(lang, 0) + 1
        
        # 成功率 (有最佳匹配的比例)
        success_count = sum(1 for log in logs if log["best_match_score"] is not None)
        success_rate = success_count / total_queries
        
        return {
            "total_queries": total_queries,
            "avg_response_time": avg_response_time,
            "mode_distribution": mode_counts,
            "language_distribution": lang_counts,
            "success_rate": success_rate,
        }
