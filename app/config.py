"""全局配置与常量。"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESPONSES_DIR = BASE_DIR / "responses"
# 数据文件路径
XIAOHUANGJI_CORPUS_FILE = DATA_DIR / "xiaohuangji_corpus.jsonl"  # 小黄鸡语料库 (12w+)
SQUAD_CORPUS_FILE = DATA_DIR / "squad_corpus.jsonl"  # SQuAD 英文学术 (98k+)
DAILY_CORPUS_FILE = DATA_DIR / "daily_corpus.jsonl"  # 英文日常对话 (2.4w+)
CHINESE_ACADEMIC_FILE = DATA_DIR / "chinese_academic_corpus.jsonl" # 中文学术/百科 (1.8w+)
CHINESE_DAILY_CORPUS_FILE = DATA_DIR / "chinese_daily_corpus.jsonl"  # 中文日常 (7k+)
MORE_DAILY_DIALOG_FILE = DATA_DIR / "more_daily_dialog.jsonl"  # 更多英文对话 (4k+)

EMBEDDINGS_CACHE_FILE = DATA_DIR / "embeddings_cache.pt"  # 预计算的向量缓存

MODELS_DIR = BASE_DIR / "models"
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# 替换为中文专用情感模型 (UER - 京东评论微调版)
SENTIMENT_MODEL_NAME = "uer/roberta-base-finetuned-jd-binary-chinese"

# 优先使用本地模型，如果不存在则使用在线名称
EMBEDDING_MODEL = str(MODELS_DIR / "embedding_model") if (MODELS_DIR / "embedding_model").exists() else EMBEDDING_MODEL_NAME
SENTIMENT_MODEL = str(MODELS_DIR / "sentiment_model") if (MODELS_DIR / "sentiment_model").exists() else SENTIMENT_MODEL_NAME

# 对话管理配置
MAX_HISTORY = 6
FAQ_SCORE_THRESHOLD = 0.65


def ensure_directories() -> None:
    """确保关键目录存在。"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESPONSES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


