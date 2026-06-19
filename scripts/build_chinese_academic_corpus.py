"""下载并处理大规模中文学术/百科语料库（C3, CMRC2018）。"""

from __future__ import annotations

import json
from pathlib import Path

try:
    from datasets import load_dataset
except ImportError:
    print("请先安装 datasets: pip install datasets")
    exit(1)


def process_c3(dataset, max_samples=20000):
    """处理 C3 (中文多选阅读理解) 数据集。"""
    entries = []
    count = 0
    
    for item in dataset:
        if count >= max_samples:
            break
        
        # C3 结构: context (列表), question, choice (列表), answer
        context = item.get("context", [])
        question = item.get("question", "").strip()
        answer = item.get("answer", "").strip()
        
        # 将 context 列表拼接成字符串作为背景知识（可选，这里只存问答）
        # context_text = "".join(context)
        
        if question and answer:
            entries.append({
                "question": question,
                "answer": f"{answer}。",  # 简单回答
                "language": "zh",
                "source": "c3_academic",
            })
            count += 1
            
    return entries


def process_cmrc2018(dataset, max_samples=20000):
    """处理 CMRC 2018 (中文机器阅读理解) 数据集。"""
    entries = []
    count = 0
    
    for item in dataset:
        if count >= max_samples:
            break
        
        question = item.get("question", "").strip()
        answers = item.get("answers", {})
        
        answer_text = ""
        if isinstance(answers, dict) and "text" in answers:
            texts = answers["text"]
            if texts and isinstance(texts, list):
                answer_text = texts[0]
        
        if question and answer_text:
            entries.append({
                "question": question,
                "answer": answer_text,
                "language": "zh",
                "source": "cmrc2018_academic",
            })
            count += 1
            
    return entries


def process_csl(dataset, max_samples=20000):
    """处理 CSL (中文科学文献) 数据集。"""
    entries = []
    count = 0
    
    for item in dataset:
        if count >= max_samples:
            break
        
        # CSL 结构: abst (摘要), keyword (关键词列表)
        abstract = item.get("abst", "").strip()
        keywords = item.get("keyword", [])
        
        if abstract:
            # 构造问答：问题=关键词+知识，答案=摘要
            if keywords:
                kw_str = " ".join(keywords[:3])
                question = f"关于 {kw_str} 的科学知识"
            else:
                question = f"科学知识摘要：{abstract[:20]}..."
                
            answer = abstract
            
            entries.append({
                "question": question,
                "answer": answer,
                "language": "zh",
                "source": "csl_science",
            })
            count += 1
            
    return entries


def main():
    """下载并处理大规模中文 AI/学术语料库。"""
    output_path = Path(__file__).parent.parent / "app" / "data" / "chinese_academic_corpus.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    all_entries = []
    
    # 1. 下载 HC3 (高质量中文问答，包含大量百科/AI知识)
    try:
        print("\n正在下载 HC3 (中文百科问答)...")
        # 直接加载全部，稍后筛选中文
        dataset = load_dataset("Hello-SimpleAI/HC3", "all", split="train")
        print(f"成功加载 HC3，正在筛选中文数据...")
        
        zh_entries = []
        for item in dataset:
            q = item.get("question", "")
            if q and any('\u4e00' <= char <= '\u9fff' for char in q):
                zh_entries.append(item)
                if len(zh_entries) >= 30000: # 获取 3万条
                    break
        
        entries = process_hc3(zh_entries, max_samples=30000)
        all_entries.extend(entries)
        print(f"提取了 {len(entries)} 条 HC3 中文问答")
    except Exception as e:
        print(f"HC3 下载失败: {e}")

    # 2. 下载 CSL (加大采样量)
    try:
        print("\n正在下载 CSL (中文科学文献)...")
        dataset = load_dataset("clue", "csl", split="train")
        print(f"成功加载 CSL，共 {len(dataset)} 条记录")
        entries = process_csl(dataset, max_samples=20000) # 增加到 2万条
        all_entries.extend(entries)
        print(f"提取了 {len(entries)} 条 CSL 问答")
    except Exception as e:
        print(f"CSL 下载失败: {e}")

    # 3. 下载 C3 (加大采样量)
    try:
        print("\n正在下载 C3 (中文阅读理解)...")
        dataset = load_dataset("clue", "c3", split="train")
        print(f"成功加载 C3，共 {len(dataset)} 条记录")
        entries = process_c3(dataset, max_samples=20000) # 增加到 2万条
        all_entries.extend(entries)
        print(f"提取了 {len(entries)} 条 C3 问答")
    except Exception as e:
        print(f"C3 下载失败: {e}")

    # 2. 下载 CMRC 2018 (片段抽取)
    try:
        print("\n正在下载 CMRC 2018...")
        dataset = load_dataset("clue", "cmrc2018", split="train")
        print(f"成功加载 CMRC 2018，共 {len(dataset)} 条记录")
        entries = process_cmrc2018(dataset, max_samples=10000) # 取1万条
        all_entries.extend(entries)
        print(f"提取了 {len(entries)} 条 CMRC 2018 问答")
    except Exception as e:
        print(f"CMRC 2018 下载失败: {e}")
        
    if not all_entries:
        print("\n错误: 无法获取任何数据")
        return

    # 去重
    print("\n正在去重...")
    seen = set()
    unique_entries = []
    for entry in all_entries:
        key = entry["question"]
        if key not in seen:
            seen.add(key)
            unique_entries.append(entry)
            
    # 保存
    print(f"\n正在保存到 {output_path}...")
    with output_path.open("w", encoding="utf-8") as f:
        for entry in unique_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            
    print(f"\n[OK] 成功生成 {len(unique_entries):,} 条中文学术问答")
    print(f"   文件大小: {output_path.stat().st_size / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    main()

