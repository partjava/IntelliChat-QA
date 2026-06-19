"""对话管理核心逻辑。"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Callable, Optional

from . import config
from .faq_retriever import FAQRetriever
from .language_detector import LanguageDetector
from .sentiment_analyzer import SentimentAnalyzer
from .tokenizer_utils import (
    analyze_tokens,
    analyze_pos_tags,
    extract_entities,
    analyze_text_statistics,
    analyze_word_frequency,
    extract_keywords,
)


@dataclass
class ConversationState:
    history: list[dict[str, str]] = field(default_factory=list)
    language: str = "zh"

    def append(self, role: Literal["user", "assistant"], content: str) -> None:
        self.history.append({"role": role, "content": content})
        if len(self.history) > config.MAX_HISTORY:
            self.history = self.history[-config.MAX_HISTORY :]

    def reset(self) -> None:
        self.history.clear()
        self.language = "zh"


class DialogManager:
    """综合语言检测、FAQ、情感分析的对话管理器。"""

    def __init__(self, progress_callback: Callable[[float, str], None] | None = None, retrieval_mode: str = "dense", use_reranker: bool = False, use_query_rewriter: bool = False) -> None:
        """
        初始化对话管理器。
        
        Args:
            progress_callback: 进度回调
            retrieval_mode: 检索模式 ("dense", "sparse", "hybrid")
            use_reranker: 是否使用 Cross-Encoder 重排序
            use_query_rewriter: 是否使用 Query 改写
        """
        config.ensure_directories()
        self.language_detector = LanguageDetector()
        self.sentiment_analyzer = SentimentAnalyzer()
        self.retrieval_mode = retrieval_mode
        self.use_reranker = use_reranker
        self.use_query_rewriter = use_query_rewriter
        
        # 根据模式初始化检索器
        if retrieval_mode == "hybrid":
            from .hybrid_retriever import HybridRetriever
            self.faq_retriever = HybridRetriever(
                progress_callback=progress_callback,
                use_reranker=use_reranker,
                use_query_rewriter=use_query_rewriter
            )
        elif retrieval_mode == "sparse":
            from .bm25_retriever import BM25Retriever
            self.faq_retriever = BM25Retriever()
        else:  # dense
            self.faq_retriever = FAQRetriever(progress_callback=progress_callback)
        
        self.state = ConversationState()
        self.responses = self._load_responses()

    def _load_responses(self) -> dict[str, dict]:
        responses = {}
        for lang in ("zh", "en"):
            file_path = config.RESPONSES_DIR / f"{lang}.json"
            if file_path.exists():
                with file_path.open("r", encoding="utf-8") as f:
                    responses[lang] = json.load(f)
        return responses

    def _pick_response(self, lang: str, key: str) -> str:
        options = self.responses.get(lang, {}).get(key) or self.responses.get("en", {}).get(key)
        if isinstance(options, list):
            return random.choice(options)
        return ""

    def reset(self) -> None:
        self.state.reset()

    def chat(self, message: str) -> dict:
        language = self.language_detector.detect(message)
        self.state.language = language
        sentiment = self.sentiment_analyzer.analyze(message)
        self.state.append("user", message)

        # 处理 reset 命令
        if message.strip().lower() in {"reset", "restart"} or "重置" in message:
            self.reset()
            reply = self._pick_response(language, "greeting") or "会话已重置。我们重新开始吧！"
            self.state.append("assistant", reply)
            tokens = analyze_tokens(message, language)
            pos_tags = analyze_pos_tags(message, language)
            entities = extract_entities(message, language)
            text_stats = analyze_text_statistics(message, language)
            word_freq = analyze_word_frequency(tokens, top_k=10)
            keywords = extract_keywords(message, language, top_k=10)
            pipeline = [
                {"step": "language_detection", "output": {"language": language}},
                {"step": "text_statistics", "output": text_stats},
                {"step": "tokenization", "output": {"tokens_count": len(tokens)}},
                {"step": "pos_tagging", "output": {"tags_count": len(pos_tags)}},
                {"step": "named_entity_recognition", "output": {"entities_found": sum(len(v) for v in entities.values())}},
                {"step": "word_frequency_analysis", "output": {"top_words": len(word_freq)}},
                {"step": "keyword_extraction", "output": {"keywords_count": len(keywords)}},
                {"step": "sentiment_analysis", "output": sentiment},
                {"step": "system_command", "output": "reset"},
                {"step": "response_strategy", "output": "system"},
            ]
            return self._build_payload(
                reply,
                language,
                sentiment,
                source="system",
                tokens=tokens,
                pos_tags=pos_tags,
                entities=entities,
                text_stats=text_stats,
                word_freq=word_freq,
                keywords=keywords,
                pipeline=pipeline,
            )

        faq_match, candidates = self.faq_retriever.retrieve(message, language, top_k=3)
        if faq_match:
            reply = faq_match["answer"]
            source = faq_match.get("source", "faq")
        else:
            reply = self._fallback_reply(language, sentiment["label"])
            source = "fallback"

        self.state.append("assistant", reply)
        tokens = analyze_tokens(message, language)
        pos_tags = analyze_pos_tags(message, language)
        entities = extract_entities(message, language)
        text_stats = analyze_text_statistics(message, language)
        word_freq = analyze_word_frequency(tokens, top_k=10)
        keywords = extract_keywords(message, language, top_k=10)
        pipeline = [
            {"step": "language_detection", "output": {"language": language}},
            {"step": "text_statistics", "output": text_stats},
            {"step": "tokenization", "output": {"tokens_count": len(tokens)}},
            {"step": "pos_tagging", "output": {"tags_count": len(pos_tags)}},
            {"step": "named_entity_recognition", "output": {"entities_found": sum(len(v) for v in entities.values())}},
            {"step": "word_frequency_analysis", "output": {"top_words": len(word_freq)}},
            {"step": "keyword_extraction", "output": {"keywords_count": len(keywords)}},
            {"step": "sentiment_analysis", "output": sentiment},
            {
                "step": "semantic_retrieval",
                "output": {
                    "matched": bool(faq_match),
                    "source": faq_match.get("source") if faq_match else None,
                    "similarity_score": faq_match.get("score") if faq_match else None,
                },
            },
            {"step": "response_strategy", "output": source},
        ]
        return self._build_payload(
            reply,
            language,
            sentiment,
            source=source,
            faq=faq_match,
            candidates=candidates,
            tokens=tokens,
            pos_tags=pos_tags,
            entities=entities,
            text_stats=text_stats,
            word_freq=word_freq,
            keywords=keywords,
            pipeline=pipeline,
        )

    def _fallback_reply(self, language: str, sentiment_label: str) -> str:
        base = self._pick_response(language, "fallback")
        hints = self.responses.get(language, {}).get("sentiment_hint", {})
        sentiment_hint = hints.get(sentiment_label, "")
        return f"{base} {sentiment_hint}".strip()

    def _build_payload(
        self,
        reply: str,
        language: str,
        sentiment: dict,
        source: str,
        faq: dict | None = None,
        candidates: list[dict] | None = None,
        tokens: list[str] | None = None,
        pos_tags: list[tuple] | None = None,
        entities: dict | None = None,
        text_stats: dict | None = None,
        word_freq: list[tuple] | None = None,
        keywords: list[tuple] | None = None,
        pipeline: list[dict] | None = None,
    ) -> dict:
        return {
            "reply": reply,
            "language": language,
            "sentiment": sentiment,
            "source": source,
            "faq": faq,
            "history": self.state.history,
            "candidates": candidates or [],
            "tokens": tokens or [],
            "pos_tags": pos_tags or [],
            "entities": entities or {},
            "text_stats": text_stats or {},
            "word_freq": word_freq or [],
            "keywords": keywords or [],
            "pipeline": pipeline or [],
        }

