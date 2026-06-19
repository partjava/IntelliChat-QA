"""语言检测模块。"""

from langdetect import DetectorFactory, LangDetectException, detect

# 让 langdetect 结果可复现
DetectorFactory.seed = 42


class LanguageDetector:
    """封装 langdetect，提供更安全的语言预测。"""

    fallback: str

    def __init__(self, fallback: str = "zh") -> None:
        self.fallback = fallback

    def detect(self, text: str) -> str:
        """检测文本语言，强制返回 'zh' 或 'en'。"""
        if not text:
            return self.fallback
            
        # 1. 优先使用正则判断是否包含中文
        if any('\u4e00' <= char <= '\u9fff' for char in text):
            return "zh"
            
        # 2. 尝试使用 langdetect
        try:
            lang = detect(text)
            # 如果检测结果是英文或其变体，返回 en
            if lang.startswith("en"):
                return "en"
            # 如果检测出是其他拉丁语系语言（如德语、法语），通常也是用户输入的英文短句误判
            # 在只有中英场景下，非中文的拉丁字符输入，都视为英文
            return "en"
        except LangDetectException:
            return self.fallback

