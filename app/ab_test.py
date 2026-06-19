"""简化的 A/B 测试框架。"""

from __future__ import annotations

from typing import Dict, List, Any
import random


class ABTestFramework:
    """A/B 测试框架。"""
    
    def __init__(self):
        """初始化 A/B 测试框架。"""
        self.experiments = {}
        self.results = {}
    
    def create_experiment(
        self,
        experiment_name: str,
        variant_a: str,
        variant_b: str,
        description: str = ""
    ):
        """
        创建一个 A/B 测试实验。
        
        Args:
            experiment_name: 实验名称
            variant_a: 变体 A 的描述
            variant_b: 变体 B 的描述
            description: 实验描述
        """
        self.experiments[experiment_name] = {
            "variant_a": variant_a,
            "variant_b": variant_b,
            "description": description,
        }
        self.results[experiment_name] = {
            "a": [],
            "b": []
        }
    
    def assign_variant(self, experiment_name: str, user_id: str = None) -> str:
        """
        为用户分配变体。
        
        Args:
            experiment_name: 实验名称
            user_id: 用户 ID (可选，用于一致性分配)
            
        Returns:
            "a" 或 "b"
        """
        if user_id:
            # 基于用户 ID 的哈希值进行一致性分配
            return "a" if hash(user_id) % 2 == 0 else "b"
        else:
            # 随机分配
            return random.choice(["a", "b"])
    
    def record_result(
        self,
        experiment_name: str,
        variant: str,
        metric_value: float
    ):
        """
        记录一个结果。
        
        Args:
            experiment_name: 实验名称
            variant: 变体 ("a" 或 "b")
            metric_value: 指标值
        """
        if experiment_name in self.results:
            self.results[experiment_name][variant].append(metric_value)
    
    def get_summary(self, experiment_name: str) -> Dict[str, Any]:
        """
        获取实验总结。
        
        Args:
            experiment_name: 实验名称
            
        Returns:
            包含统计信息的字典
        """
        if experiment_name not in self.results:
            return {}
        
        results_a = self.results[experiment_name]["a"]
        results_b = self.results[experiment_name]["b"]
        
        if not results_a or not results_b:
            return {
                "experiment": experiment_name,
                "error": "Insufficient data"
            }
        
        avg_a = sum(results_a) / len(results_a)
        avg_b = sum(results_b) / len(results_b)
        
        improvement = ((avg_b - avg_a) / avg_a * 100) if avg_a != 0 else 0
        
        return {
            "experiment": experiment_name,
            "variant_a": {
                "name": self.experiments[experiment_name]["variant_a"],
                "count": len(results_a),
                "avg": avg_a,
            },
            "variant_b": {
                "name": self.experiments[experiment_name]["variant_b"],
                "count": len(results_b),
                "avg": avg_b,
            },
            "improvement": improvement,
            "winner": "B" if avg_b > avg_a else "A" if avg_a > avg_b else "Tie"
        }
