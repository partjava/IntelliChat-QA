# IntelliChat 智能问答系统项目指导书

## 一、项目简介
本项目（IntelliChat）构建了一个专业级的多语言智能问答系统，结合了企业/个人知识库与先进的 NLP 技术。系统支持混合检索（Hybrid Retrieval）、情感分析以及实时的 NLP 流水线可视化展示。

![IntelliChat 首页](images/home.png)

## 二、核心功能
- **多语言对话**：自动识别并支持中文/英文输入与回复。
- **混合检索增强 (RAG)**：
    - **Dense Retrieval**：基于语义向量的深度检索。
    - **Sparse Retrieval**：基于 BM25 的关键词检索。
    - **Re-ranking**：使用 Cross-Encoder 进行精细化重排序。
- **情感分析**：实时分析用户情绪，并生成情感趋势图表。
- **可视化分析**：
    - 实时展示 NLP 处理流程（分词、NER、检索候选）。
    - 知识库数据分布统计。
- **Web 交互界面**：基于 Streamlit 的现代化响应式 UI。

## 三、技术选型
- **编程语言**：Python 3.10+
- **核心框架**：
    - **Web**：Streamlit, FastAPI
    - **NLP**：Transformers, Sentence-Transformers, Spacy/NLTK
    - **Visualization**：Plotly Express
- **环境管理**：Anaconda / venv

## 四、环境准备
1. 激活环境：
   ```bash
   # 假设已创建名为 qa_venv 的虚拟环境
   .\qa_venv\Scripts\activate
   ```
2. 安装依赖（如果尚未安装）：
   ```bash
   pip install -r requirements.txt
   ```

## 五、运行指南
在 `qa` 目录下运行以下命令启动应用：
```bash
streamlit run ui_app.py
```

## 六、项目结构
```
qa/
├── ui_app.py                # Streamlit 主应用程序入口
├── api.py                   # FastAPI 后端接口
├── requirements.txt         # Python 依赖清单
├── README.md                # 项目说明文档
├── app/                     # 核心代码库
│   ├── __init__.py
│   ├── config.py            # 全局配置与常量
│   ├── dialog_manager.py    # 对话管理核心逻辑
│   ├── faq_retriever.py     # 语义向量检索
│   ├── bm25_retriever.py    # BM25 关键词检索
│   ├── hybrid_retriever.py  # 混合检索融合
│   ├── reranker.py          # Cross-Encoder 重排序
│   ├── query_rewriter.py    # 查询改写与同义词扩展
│   ├── language_detector.py # 语言检测
│   ├── sentiment_analyzer.py# 情感分析
│   ├── tokenizer_utils.py   # 分词、NER、词性标注
│   ├── metrics.py           # 评估指标
│   ├── ab_test.py           # A/B 测试框架
│   ├── query_logger.py      # 查询日志记录
│   ├── responses/           # 多语言回复模板
│   └── data/                # 语料库与向量缓存
└── scripts/                 # 数据构建与下载脚本
```

## 七、数据集说明

本项目使用以下公开数据集构建知识库语料。所有数据均来自开源许可的数据集，仅供学术研究与演示用途。

### 数据集下载

首次运行前需要构建语料库，在项目根目录执行：

```bash
# 安装额外依赖
pip install datasets requests

# 构建所有数据集（按需执行，非必须全部运行）
python scripts/build_xiaohuangji_corpus.py    # 小黄鸡中文语料
python scripts/build_chinese_academic_corpus.py # 中文学术语料
python scripts/download_squad.py               # SQuAD 英文学术语料
python scripts/build_chinese_daily_corpus.py   # 中文日常对话语料
python scripts/build_daily_corpus.py           # 英文日常对话语料
python scripts/build_more_daily_dialog.py      # 更多英文对话语料
```

> 首次启动应用时，系统会自动计算向量索引并缓存到 `app/data/embeddings_cache.pt`，此过程可能需要几分钟。

### 中文数据集

| 数据集 | 文件 | 条目数 | 来源 | 许可证 |
|--------|------|--------|------|--------|
| 小黄鸡语料库 | `xiaohuangji_corpus.jsonl` | 122,747 | [小黄鸡](https://github.com/kangzhongjie/seq2seq-chatbot) | Apache 2.0 |
| CLUE 中文基准 | `chinese_daily_corpus.jsonl` | 7,527 | [CLUE](https://github.com/CLUEbenchmark/CLUE) | Open Data (ODbL) |
| CSL 科学文献 | `chinese_academic_corpus.jsonl` | 38,232 | [CSL](https://github.com/DeepGraphLearning/TextualFactVerification) | CC BY 4.0 |

### 英文数据集

| 数据集 | 文件 | 条目数 | 来源 | 许可证 |
|--------|------|--------|------|--------|
| SQuAD 2.0 | `squad_corpus.jsonl` | 98,169 | [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/) | CC BY 4.0 |
| DailyDialog | `daily_corpus.jsonl` | 24,808 | [DailyDialog](http://yanran.li/dailydialog) | CC BY-NC-SA 4.0 |
| Blended Skill Talk | `more_daily_dialog.jsonl` | 4,588 | [BlendedSkillTalk](https://parl.ai/projects/blended_skill_talk/) | MIT |

> `embeddings_cache.pt` 为预计算的向量索引缓存，首次启动时系统会自动从语料库构建。

### 模型说明

| 模型 | 用途 | 大小 | 来源 |
|------|------|------|------|
| `paraphrase-multilingual-MiniLM-L12-v2` | 多语言语义编码 | ~480MB | [HuggingFace](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)（由 `sentence-transformers` 库加载） |
| `roberta-base-finetuned-jd-binary-chinese` | 中文情感分析 | ~391MB | [HuggingFace](https://huggingface.co/uer/roberta-base-finetuned-jd-binary-chinese) |

> 模型首次运行时由 `sentence-transformers` 和 `transformers` 库自动下载。

## 八、进阶建议
- 尝试在 `ui_app.py` 中开启 "Hybrid" 检索模式并启用 "Reranker" 以获得最佳效果。
- 观察右侧分析面板中的 "检索置信度" 来优化知识库内容。