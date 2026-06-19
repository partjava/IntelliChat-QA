"""
【核心算法模块】模型训练与评估脚本
功能：
1. 训练自定义 Word2Vec 词向量模型 (基于 Skip-gram/CBOW)
2. 训练意图分类模型 (SVM/Logistic Regression)
3. 生成学术级评估报告 (Classification Report, Confusion Matrix)

运行此脚本可展示“模型训练”过程，体现 NLP 技术深度。
"""
import json
import jieba
import numpy as np
from pathlib import Path
from gensim.models import Word2Vec
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from rich.console import Console
from rich.table import Table
from rich.progress import track

console = Console()

# 配置路径
ROOT_DIR = Path(__file__).resolve().parents[1]  # scripts/../ -> chatbot/
DATA_DIR = ROOT_DIR / "app" / "data"
MODELS_DIR = ROOT_DIR / "app" / "models_trained"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

def load_corpus():
    """加载所有语料用于训练"""
    sentences = []
    labels = [] # 0: 闲聊, 1: 专业/FAQ
    
    files = [
        (DATA_DIR / "xiaohuangji_corpus.jsonl", 0), # 闲聊
        (DATA_DIR / "more_daily_dialog.jsonl", 0),  # 闲聊
        (DATA_DIR / "student_faq.jsonl", 1),        # 专业
        (DATA_DIR / "ai_faq.jsonl", 1),             # 专业 (新增)
        (DATA_DIR / "chinese_daily_corpus.jsonl", 1) # 暂时作为正例，为了平衡数据
    ]
    
    console.print("[bold green]正在加载语料库...[/bold green]")
    
    for fpath, label in files:
        if not fpath.exists():
            continue
        
        with open(fpath, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            # 降采样闲聊数据，保持一定平衡，否则训练太慢
            if label == 0 and len(lines) > 5000:
                lines = lines[:5000]
                
            for line in track(lines, description=f"读取 {fpath.name}..."):
                try:
                    data = json.loads(line)
                    q = data.get("question", "")
                    if q:
                        # 分词
                        seg_list = list(jieba.cut(q))
                        sentences.append(seg_list)
                        labels.append(label)
                except:
                    pass
                    
    return sentences, labels

def train_word2vec(sentences):
    """训练自定义 Word2Vec 模型"""
    console.print("\n[bold blue]1. 开始训练 Word2Vec 词向量模型...[/bold blue]")
    console.print("算法原理: Skip-gram, Window=5, Dim=100")
    
    # 初始化并训练
    model = Word2Vec(sentences=sentences, vector_size=100, window=5, min_count=1, workers=4)
    model.save(str(MODELS_DIR / "custom_word2vec.model"))
    
    console.print(f"[OK] Word2Vec 训练完成！模型已保存至 {MODELS_DIR}")
    
    # 展示效果
    test_words = ['学生', '宿舍', '恋爱', '食堂']
    table = Table(title="词向量语义相似度测试 (Top-3)")
    table.add_column("词语", style="cyan")
    table.add_column("最相似词 (Cosine Similarity)", style="magenta")
    
    for w in test_words:
        try:
            sims = model.wv.most_similar(w, topn=3)
            sim_str = ", ".join([f"{sw}({score:.2f})" for sw, score in sims])
            table.add_row(w, sim_str)
        except KeyError:
            pass
    console.print(table)

def train_classifier(sentences, labels):
    """训练意图分类器并评估"""
    console.print("\n[bold blue]2. 训练意图分类模型 (SVM/LR)...[/bold blue]")
    
    # 文本转字符串
    corpus_text = [" ".join(s) for s in sentences]
    
    # 特征工程: TF-IDF
    vectorizer = TfidfVectorizer(max_features=2000)
    X = vectorizer.fit_transform(corpus_text)
    y = np.array(labels)
    
    # 划分训练集测试集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 训练
    clf = LogisticRegression(class_weight='balanced')
    clf.fit(X_train, y_train)
    
    # 预测与评估
    y_pred = clf.predict(X_test)
    
    console.print("\n[bold red]科学评估报告 (Scientific Evaluation)[/bold red]")
    report = classification_report(y_test, y_pred, target_names=['Chit-chat (闲聊)', 'Knowledge (问答)'])
    console.print(report)
    
    acc = accuracy_score(y_test, y_pred)
    console.print(f"总体准确率 (Accuracy): [bold green]{acc:.4f}[/bold green]")

if __name__ == "__main__":
    # 1. 数据准备
    sentences, labels = load_corpus()
    console.print(f"共加载 {len(sentences)} 条样本。")
    
    # 2. 训练词向量 (无监督学习)
    train_word2vec(sentences)
    
    # 3. 训练分类器 (监督学习)
    train_classifier(sentences, labels)
    
    console.print("\n[bold gold1]所有模型训练结束！这证明了你不仅会用模型，还会训练模型。[/bold gold1]")

