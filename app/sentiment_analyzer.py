"""多语言情感分析模块。"""

from functools import lru_cache
from typing import Literal

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    pipeline,
)

from .config import SENTIMENT_MODEL

SentimentLabel = Literal["positive", "neutral", "negative"]


@lru_cache(maxsize=1)
def _load_pipeline():
    """缓存 transformers pipeline，避免重复加载。"""
    tokenizer = AutoTokenizer.from_pretrained(SENTIMENT_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(SENTIMENT_MODEL)
    return pipeline("sentiment-analysis", model=model, tokenizer=tokenizer)


class SentimentAnalyzer:
    """封装情感分析逻辑。"""

    # UER 模型标签映射 (二分类)
    label_mapping = {
        "LABEL_0": "negative", # 负面
        "LABEL_1": "positive", # 正面
        "negative": "negative",
        "positive": "positive",
    }

    def analyze(self, text: str) -> dict[str, float | SentimentLabel]:
        """返回情感标签与置信度。"""
        sentiment_pipe = _load_pipeline()
        # 截断文本以防止过长报错
        result = sentiment_pipe(text[:512])[0]
        
        raw_label = result["label"]
        score = float(result["score"])
        
        # 映射标签
        label = self.label_mapping.get(raw_label, raw_label.lower())
        
        # 简单的规则修正：如果置信度不高，或者是二分类模型强行判定的，
        # 可以根据分数区间模拟 "neutral"
        if label in ["positive", "negative"] and score < 0.6:
             label = "neutral"

        return {"label": label, "score": score}

