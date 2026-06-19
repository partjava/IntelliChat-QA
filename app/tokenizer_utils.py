"""分词、词性标注与命名实体识别工具。"""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Tuple

import jieba
import jieba.posseg as pseg


def analyze_tokens(text: str, language: str) -> List[str]:
    """根据语言简单分词，中文用 jieba，英文用单词切分。"""
    text = text.strip()
    if not text:
        return []
    if language.startswith("zh"):
        return [tok for tok in jieba.lcut(text) if tok.strip()]
    pattern = re.compile(r"[A-Za-z0-9']+")
    return [match.group(0).lower() for match in pattern.finditer(text)]


def analyze_pos_tags(text: str, language: str) -> List[Tuple[str, str]]:
    """词性标注：返回 (词, 词性) 列表。"""
    text = text.strip()
    if not text:
        return []
    if language.startswith("zh"):
        # 中文使用 jieba 词性标注
        return [(word, flag) for word, flag in pseg.cut(text) if word.strip()]
    else:
        # 英文简单词性标注（基于规则）
        tokens = analyze_tokens(text, language)
        pos_tags = []
        for token in tokens:
            if token.isdigit():
                pos = "CD"  # 数字
            elif token[0].isupper():
                pos = "NNP"  # 专有名词
            elif token.endswith(("ing", "ed")):
                pos = "V"  # 动词
            elif token.endswith(("ly",)):
                pos = "RB"  # 副词
            elif token.endswith(("tion", "sion", "ness", "ment")):
                pos = "NN"  # 名词
            elif token.endswith(("ful", "ous", "ive", "al")):
                pos = "JJ"  # 形容词
            else:
                pos = "NN"  # 默认名词
            pos_tags.append((token, pos))
        return pos_tags


def extract_entities(text: str, language: str) -> Dict[str, List[str]]:
    """简单的命名实体识别：提取时间、地点、人物等。"""
    entities: Dict[str, List[str]] = {"TIME": [], "LOCATION": [], "PERSON": [], "ORGANIZATION": []}
    text = text.strip()
    if not text:
        return entities
    
    if language.startswith("zh"):
        # 中文实体识别（基于规则和 jieba 词性）
        pos_tags = analyze_pos_tags(text, language)
        for word, pos in pos_tags:
            if pos in ["nr", "nrf", "nrj"]:  # 人名
                entities["PERSON"].append(word)
            elif pos in ["ns", "nsf"]:  # 地名
                entities["LOCATION"].append(word)
            elif pos in ["nt", "ntc", "nto", "nts", "ntu"]:  # 机构名
                entities["ORGANIZATION"].append(word)
            elif pos == "t":  # 时间
                entities["TIME"].append(word)
            # 时间模式匹配
            if re.search(r"\d+[年月日时分秒]", word):
                entities["TIME"].append(word)
    else:
        # 英文实体识别（基于规则）
        tokens = analyze_tokens(text, language)
        # 时间模式
        time_pattern = re.compile(r"\d{1,2}:\d{2}|\d{1,2}/\d{1,2}/\d{4}|\d{4}-\d{2}-\d{2}")
        for match in time_pattern.finditer(text):
            entities["TIME"].append(match.group())
        # 大写单词可能是专有名词
        caps_words = re.findall(r"\b[A-Z][a-z]+\b", text)
        for word in caps_words:
            if word.lower() not in ["i", "the", "a", "an", "is", "are", "was", "were"]:
                entities["PERSON"].append(word)
    
    # 去重
    for key in entities:
        entities[key] = list(set(entities[key]))
    return entities


def analyze_text_statistics(text: str, language: str) -> Dict:
    """文本统计分析：字数、词数、句子数等。"""
    stats = {
        "char_count": len(text),
        "word_count": 0,
        "sentence_count": 0,
        "paragraph_count": 0,
    }
    
    if not text.strip():
        return stats
    
    # 词数统计
    tokens = analyze_tokens(text, language)
    stats["word_count"] = len(tokens)
    
    # 句子数统计
    if language.startswith("zh"):
        # 中文句子分隔符
        sentences = re.split(r"[。！？；\n]+", text)
        stats["sentence_count"] = len([s for s in sentences if s.strip()])
    else:
        # 英文句子分隔符
        sentences = re.split(r"[.!?\n]+", text)
        stats["sentence_count"] = len([s for s in sentences if s.strip()])
    
    # 段落数统计
    paragraphs = [p for p in text.split("\n\n") if p.strip()]
    stats["paragraph_count"] = len(paragraphs)
    
    return stats


def analyze_word_frequency(tokens: List[str], top_k: int = 10) -> List[Tuple[str, int]]:
    """词频分析：返回高频词列表。"""
    if not tokens:
        return []
    # 过滤停用词和标点
    stop_words = {"的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一", "一个", "上", "也", "很", "到", "说", "要", "去", "你", "会", "着", "没有", "看", "好", "自己", "这", "the", "a", "an", "is", "are", "was", "were", "be", "been", "have", "has", "had", "do", "does", "did", "will", "would", "can", "could", "should", "may", "might"}
    filtered = [t for t in tokens if t.strip() and t.lower() not in stop_words and len(t) > 1]
    counter = Counter(filtered)
    return counter.most_common(top_k)


def extract_keywords(text: str, language: str, top_k: int = 10) -> List[Tuple[str, float]]:
    """关键词提取：基于词频和词性。"""
    if not text.strip():
        return []
    
    pos_tags = analyze_pos_tags(text, language)
    # 只保留名词、动词、形容词
    if language.startswith("zh"):
        important_pos = {"n", "nr", "ns", "nt", "nz", "v", "vn", "a", "an"}  # 名词、动词、形容词
    else:
        important_pos = {"NN", "NNS", "NNP", "NNPS", "VB", "VBD", "VBG", "VBN", "VBP", "VBZ", "JJ", "JJR", "JJS"}
    
    # 提取重要词
    important_words = []
    for word, pos in pos_tags:
        if any(pos.startswith(p) for p in important_pos):
            important_words.append(word)
    
    # 计算词频
    counter = Counter(important_words)
    total = sum(counter.values())
    if total == 0:
        return []
    
    # 计算 TF 分数（词频 / 总词数）
    keywords = [(word, count / total) for word, count in counter.most_common(top_k)]
    return keywords



