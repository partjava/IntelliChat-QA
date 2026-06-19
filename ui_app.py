"""Streamlit 演示界面，专业级 NLP 系统展示。"""

from __future__ import annotations

import time
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from collections import Counter

from app import DialogManager

# ==============================================================================
# 1. 页面配置与样式优化
# ==============================================================================
st.set_page_config(
    page_title="IntelliChat - 多语言智能问答系统",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义 CSS 让界面更像原生 App
st.markdown("""
<style>
    .main-header {font-size: 2.5rem; font-weight: 700; color: #1E88E5; margin-bottom: 1rem;}
    .sub-header {font-size: 1.1rem; color: #666; margin-bottom: 2rem;}
    .chat-container {background-color: #f5f5f5; border-radius: 10px; padding: 20px; margin-bottom: 20px;}
    .stChatMessage {background-color: white; border-radius: 10px; box-shadow: 0 2px 5px rgba(0,0,0,0.05);}
    .metric-card {background-color: white; padding: 15px; border-radius: 8px; border: 1px solid #eee; box-shadow: 0 2px 5px rgba(0,0,0,0.03);}
</style>
""", unsafe_allow_html=True)

# 数据源名称映射
SOURCE_NAME_MAP = {
    "english_academic": "SQuAD (英文学术)",
    "chinese_academic": "CLUE (中文学术)",
    "xiaohuangji": "小黄鸡 (中文闲聊)",
    "more_daily_dialog": "MoreDaily (英文对话)",
    "chinese_daily": "ChineseDaily (中文日常)",
    "daily_dialog": "DailyDialog (英文日常)",
    "csl_science": "CSL Science (中文科学)",
    "blended_skill_talk": "Blended Skill Talk (英文对话)",
    "cmrc2018_academic": "CMRC 2018 (中文阅读理解)",
    "c3_academic": "C3 (中文多选阅读)",
    "clue": "CLUE (中文基准)",
    "blended_skill": "Blended Skill (混合对话)",
}

# ==============================================================================
# 2. 系统初始化（带缓存）
# ==============================================================================
@st.cache_resource(show_spinner=False)
def get_dialog_manager(_progress_callback=None, _retrieval_mode="dense", _use_reranker=False):
    """获取 DialogManager 单例。"""
    return DialogManager(progress_callback=_progress_callback, retrieval_mode=_retrieval_mode, use_reranker=_use_reranker)

def initialize_system():
    """系统初始化流程可视化。"""
    if "dialog_manager" not in st.session_state:
        placeholder = st.empty()
        with placeholder.container():
            st.info("🚀 系统正在启动，正在加载知识库向量索引 (首次加载可能需要几分钟)...")
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            def update_progress(p: float, msg: str):
                progress_bar.progress(p)
                status_text.text(f"⏳ {msg}")

            try:
                # 获取选择的检索模式 和 reranker 设置
                retrieval_mode = st.session_state.get("current_retrieval_mode", "hybrid")
                use_reranker = st.session_state.get("use_reranker", False)
                st.session_state.dialog_manager = get_dialog_manager(
                    _progress_callback=update_progress,
                    _retrieval_mode=retrieval_mode,
                    _use_reranker=use_reranker
                )
                st.session_state.history = []
                st.session_state.last_result = None
                st.session_state.sentiment_history = [] # 记录情感变化
                
                # 获取实际加载的数据量
                manager = st.session_state.dialog_manager
                
                # 根据检索器类型获取总数
                if hasattr(manager.faq_retriever, 'items'):
                    total_items = len(manager.faq_retriever.items)
                elif hasattr(manager.faq_retriever, 'dense_retriever'):
                    total_items = len(manager.faq_retriever.dense_retriever.items)
                else:
                    total_items = 0
                
                placeholder.success(f"✅ 系统加载完成！已加载 {total_items:,} 条知识库数据。")
                time.sleep(1)
                placeholder.empty()
            except Exception as e:
                st.error(f"系统初始化失败: {e}")
                st.stop()

initialize_system()
manager: DialogManager = st.session_state.dialog_manager

# ==============================================================================
# 3. 侧边栏：系统仪表盘
# ==============================================================================
with st.sidebar:
    st.title("🧠 系统控制台")
    st.markdown("---")
    
    # 3.0 检索模式选择
    st.subheader("⚙️ 检索模式")
    retrieval_mode = st.selectbox(
        "选择检索策略",
        options=["dense", "sparse", "hybrid"],
        format_func=lambda x: {
            "dense": "🧠 Dense (语义检索)",
            "sparse": "🔍 Sparse (BM25 关键词)",
            "hybrid": "⚡ Hybrid (混合检索)"
        }[x],
        index=2,  # 默认选择 hybrid
        help="Dense: 语义相似度检索 | Sparse: BM25 关键词匹配 | Hybrid: 两者融合"
    )
    
    # 如果模式改变，清除缓存并重新初始化
    if "current_retrieval_mode" not in st.session_state:
        st.session_state.current_retrieval_mode = retrieval_mode
    
    if st.session_state.current_retrieval_mode != retrieval_mode:
        st.session_state.current_retrieval_mode = retrieval_mode
        get_dialog_manager.clear()
        st.rerun()
    
    # Reranker 开关 (仅当使用 Hybrid 模式时显示)
    if retrieval_mode == "hybrid":
        use_reranker = st.checkbox(
            "🎯 启用 Cross-Encoder 重排序",
            value=st.session_state.get("use_reranker", False),
            help="使用 Cross-Encoder 对检索结果进行精排，提高准确率（但会增加计算时间）"
        )
        
        if "use_reranker" not in st.session_state:
            st.session_state.use_reranker = use_reranker
        
        if st.session_state.use_reranker != use_reranker:
            st.session_state.use_reranker = use_reranker
            get_dialog_manager.clear()
            st.rerun()
    
    st.markdown("---")
    
    # 3.1 知识库概览
    st.subheader("📚 知识库概览")
    
    # 动态获取真实数据统计
    retriever = manager.faq_retriever
    source_counts = {}
    
    # 根据检索器类型获取 items
    if hasattr(retriever, 'items'):
        # Dense 或 Sparse retriever
        items = retriever.items
    elif hasattr(retriever, 'dense_retriever'):
        # Hybrid retriever
        items = retriever.dense_retriever.items
    else:
        items = []
    
    for item in items:
        source = item.source or "unknown"
        source_counts[source] = source_counts.get(source, 0) + 1
    
    # 映射来源名称为中文
    source_name_map = SOURCE_NAME_MAP
    
    corpus_data = {
        "来源": [source_name_map.get(k, k) for k in source_counts.keys()],
        "数量": list(source_counts.values())
    }
    
    fig_pie = px.pie(
        names=corpus_data["来源"], 
        values=corpus_data["数量"], 
        title=None,
        hole=0.4,
        color_discrete_sequence=px.colors.sequential.Blues_r
    )
    fig_pie.update_layout(margin=dict(t=0, b=0, l=0, r=0), height=200, showlegend=False)
    fig_pie.update_traces(textposition='inside', textinfo='percent+label')
    st.plotly_chart(fig_pie, use_container_width=True)
    
    st.caption(f"总收录条目: **{sum(corpus_data['数量']):,}** 条")
    
    st.markdown("---")

    # 3.2 实时情感趋势
    st.subheader("❤️ 情感趋势监控")
    if st.session_state.sentiment_history:
        df_sent = pd.DataFrame(st.session_state.sentiment_history, columns=["Turn", "Score", "Label"])
        fig_line = px.line(df_sent, x="Turn", y="Score", markers=True, color="Label", 
                           color_discrete_map={"positive": "green", "negative": "red", "neutral": "gray"})
        fig_line.update_layout(margin=dict(t=0, b=0, l=0, r=0), height=150, xaxis_title=None, yaxis_title="Confidence")
        st.plotly_chart(fig_line, use_container_width=True)
    else:
        st.info("暂无情感数据，请开始对话。")
    
    st.markdown("---")
    
    # 3.3 控制按钮
    if st.button("🔁 重置系统状态", use_container_width=True):
        manager.reset()
        st.session_state.history = []
        st.session_state.last_result = None
        st.session_state.sentiment_history = []
        st.rerun()

# ==============================================================================
# 4. 主界面：交互与分析
# ==============================================================================
st.markdown('<div class="main-header">IntelliChat 智能问答系统</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">基于 RAG 架构与 Transformer 的多语言理解引擎</div>', unsafe_allow_html=True)

# 布局：左边聊天，右边实时分析
col_chat, col_analysis = st.columns([5, 4], gap="large")

with col_chat:
    st.subheader("💬 对话窗口")
    
    # 显示历史消息
    for msg in st.session_state.history:
        with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "🤖"):
            st.write(msg["content"])
    
    # 输入框
    if prompt := st.chat_input("请输入您的问题 (支持中/英)..."):
        # 1. 用户消息上屏
        with st.chat_message("user", avatar="🧑‍💻"):
            st.write(prompt)
        
        # 2. 机器人思考与回复
        with st.chat_message("assistant", avatar="🤖"):
            # 模拟思考过程 (Chain of Thought Visualization)
            with st.status("正在进行 NLP 流水线处理...", expanded=True) as status:
                st.write("🔍 1. 语言检测与分词...")
                time.sleep(0.3) # 演示用延迟
                st.write("🧠 2. 意图识别与情感分析...")
                time.sleep(0.3)
                st.write("📚 3. 向量库检索 (Dense Retrieval)...")
                time.sleep(0.4)
                status.update(label="处理完成", state="complete", expanded=False)
            
            # 获取真实响应
            response = manager.chat(prompt)
            st.session_state.history = response["history"]
            st.session_state.last_result = response
            
            # 记录情感数据用于侧边栏展示
            sent_score = response["sentiment"].get("score", 0.5)
            sent_label = response["sentiment"].get("label", "neutral")
            st.session_state.sentiment_history.append((len(st.session_state.history)//2, sent_score, sent_label))
            
            st.write(response["reply"])
            
            # 强制刷新以更新侧边栏图表
            st.rerun()

# 右侧：深度分析面板
with col_analysis:
    result = st.session_state.last_result
    if result:
        st.subheader("📊 实时 NLP 分析")
        
        # 1. 核心指标卡片 (垂直堆叠布局)
        st.metric("语言", result["language"].upper())
        
        sentiment = result.get("sentiment", {})
        st.metric("情感倾向", 
                 sentiment.get("label", "Unknown").capitalize(),
                 f"{sentiment.get('score', 0):.2%}")
                 
        raw_source = result.get("source", "Unknown")
        display_source = SOURCE_NAME_MAP.get(raw_source, raw_source.replace('_', ' ').title())
        st.metric("回复来源", display_source)
        
        st.markdown("---")
        
        # 2. 检索置信度与来源 (如果有 FAQ 命中)
        if result.get("candidates"):
            st.write("📚 **Top-3 语义检索候选**")
            candidates = result["candidates"][:3]
            df_cand = pd.DataFrame({
                "Question": [c["question"] for c in candidates],
                "Score": [c["score"] for c in candidates],
                "Source": [c["source"] for c in candidates]
            })
            
            # 使用柱状图展示匹配分数
            fig_bar = px.bar(
                df_cand, x="Score", y="Question", orientation='h', 
                color="Score", range_x=[0, 1],
                color_continuous_scale="Viridis",
                text="Score"
            )
            fig_bar.update_traces(texttemplate='%{text:.2f}', textposition='outside')
            fig_bar.update_layout(yaxis={'categoryorder':'total ascending'}, height=250, margin=dict(l=0, r=0, t=0, b=0))
            st.plotly_chart(fig_bar, use_container_width=True)
        
        # 3. 基础 NLP 分析 (分词 & 词性)
        st.write("🧩 **分词与词性标注 (Tokenization & POS)**")
        tokens = result.get("tokens", [])
        if tokens:
            # 使用自定义 HTML/CSS 实现自动换行的 Tag 样式，比 st.code 更美观且实用
            token_html = " ".join(
                [f'<span style="background-color: #e8f0fe; color: #1a73e8; padding: 4px 8px; margin: 2px; border-radius: 4px; display: inline-block; font-family: monospace;">{t}</span>' for t in tokens]
            )
            st.markdown(f'<div style="line-height: 2.0; max-height: 200px; overflow-y: auto; padding: 10px; border: 1px solid #eee; border-radius: 8px;">{token_html}</div>', unsafe_allow_html=True)
            st.caption(f"共 {len(tokens)} 个词元 (Tokens)")
        
        # 4. 词性分布可视化
        st.write("🏷️ **词性分布 (POS Distribution)**")
        pos_tags = result.get("pos_tags", [])
        if pos_tags:
            counts = Counter([tag for _, tag in pos_tags])
            df_pos = pd.DataFrame.from_dict(counts, orient='index', columns=['Count']).reset_index()
            df_pos.columns = ['POS Tag', 'Count']
            # 使用简单的条形图而不是 treemap，避免兼容性问题
            fig_bar_pos = px.bar(df_pos, x='POS Tag', y='Count', color='Count', 
                                 color_continuous_scale='Blues')
            fig_bar_pos.update_layout(height=200, margin=dict(t=20, b=20, l=20, r=20))
            st.plotly_chart(fig_bar_pos, use_container_width=True)
        
        # 4. 实体识别结果
        entities = result.get("entities", {})
        if any(entities.values()):
            st.write("📍 **命名实体识别 (NER)**")
            # 将实体转化为 Tag 样式
            for etype, evals in entities.items():
                if evals:
                    st.markdown(f"**{etype}:** " + " ".join([f"`{e}`" for e in evals]))
        
    else:
        # 欢迎状态
        st.info("👈 请在左侧输入问题，此处将实时展示 NLP 引擎的内部处理流程。")
        st.markdown("""
        ### 💡 试一试：
        - **多语言测试**：`Can I cook in the dormitory?`
        - **情感测试**：`我考试挂科了，真的好难过。`
        - **模糊匹配**：`肚子饿了去哪吃？` (测试语义检索)
        """)
