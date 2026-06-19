"""从 Hugging Face 下载大规模中文日常对话语料库。"""

from __future__ import annotations

import json
from pathlib import Path

try:
    from datasets import load_dataset
except ImportError:
    print("请先安装 datasets: pip install datasets")
    exit(1)


def process_crosswoz(dataset, max_samples=10000):
    """处理 CrossWOZ 中文对话数据集。"""
    entries = []
    count = 0
    
    for item in dataset:
        if count >= max_samples:
            break
        
        # CrossWOZ 的结构
        if "messages" in item:
            messages = item["messages"]
            if isinstance(messages, list) and len(messages) >= 2:
                for i in range(len(messages) - 1):
                    question = messages[i].get("content", "").strip()
                    answer = messages[i + 1].get("content", "").strip()
                    
                    if question and answer and len(question) > 5 and len(answer) > 5:
                        entries.append({
                            "question": question[:200],
                            "answer": answer[:500],
                            "language": "zh",
                            "source": "crosswoz",
                        })
                        count += 1
                        if count >= max_samples:
                            break
        elif "dialogue" in item:
            dialogue = item["dialogue"]
            if isinstance(dialogue, list) and len(dialogue) >= 2:
                for i in range(len(dialogue) - 1):
                    question = str(dialogue[i]).strip()
                    answer = str(dialogue[i + 1]).strip()
                    
                    if question and answer and len(question) > 5 and len(answer) > 5:
                        entries.append({
                            "question": question[:200],
                            "answer": answer[:500],
                            "language": "zh",
                            "source": "crosswoz",
                        })
                        count += 1
                        if count >= max_samples:
                            break
    
    return entries


def process_naturalconv(dataset, max_samples=10000):
    """处理 NaturalConv 中文对话数据集。"""
    entries = []
    count = 0
    
    for item in dataset:
        if count >= max_samples:
            break
        
        # NaturalConv 的结构
        if "conversation" in item:
            conv = item["conversation"]
            if isinstance(conv, list) and len(conv) >= 2:
                for i in range(len(conv) - 1):
                    question = str(conv[i]).strip()
                    answer = str(conv[i + 1]).strip()
                    
                    if question and answer and len(question) > 5 and len(answer) > 5:
                        entries.append({
                            "question": question[:200],
                            "answer": answer[:500],
                            "language": "zh",
                            "source": "naturalconv",
                        })
                        count += 1
                        if count >= max_samples:
                            break
        elif "dialog" in item:
            dialog = item["dialog"]
            if isinstance(dialog, list) and len(dialog) >= 2:
                for i in range(len(dialog) - 1):
                    question = str(dialog[i]).strip()
                    answer = str(dialog[i + 1]).strip()
                    
                    if question and answer and len(question) > 5 and len(answer) > 5:
                        entries.append({
                            "question": question[:200],
                            "answer": answer[:500],
                            "language": "zh",
                            "source": "naturalconv",
                        })
                        count += 1
                        if count >= max_samples:
                            break
    
    return entries


def process_generic_chinese(dataset, max_samples=10000, source_name="chinese_dialog"):
    """通用中文对话处理，支持多种数据格式。"""
    entries = []
    count = 0
    
    for item in dataset:
        if count >= max_samples:
            break
        
        # 1. 尝试对话格式
        for key in ["dialog", "dialogue", "conversation", "messages", "utterances", "history"]:
            if key in item:
                data = item[key]
                if isinstance(data, list) and len(data) >= 2:
                    for i in range(len(data) - 1):
                        question = str(data[i]).strip()
                        answer = str(data[i + 1]).strip()
                        
                        # 检查是否包含中文字符
                        has_chinese = any('\u4e00' <= char <= '\u9fff' for char in question)
                        if not has_chinese:
                            has_chinese = any('\u4e00' <= char <= '\u9fff' for char in answer)
                        
                        if question and answer and len(question) > 5 and len(answer) > 5 and has_chinese:
                            entries.append({
                                "question": question[:200],
                                "answer": answer[:500],
                                "language": "zh",
                                "source": source_name,
                            })
                            count += 1
                            if count >= max_samples:
                                break
                    if count >= max_samples:
                        break
                    return entries  # 找到对话格式就返回
        
        # 2. 尝试问答格式（阅读理解）
        if "question" in item and "answers" in item:
            question = str(item.get("question", "")).strip()
            answers = item.get("answers", {})
            
            if isinstance(answers, dict) and "text" in answers:
                answer_list = answers["text"]
                if isinstance(answer_list, list) and len(answer_list) > 0:
                    answer = answer_list[0].strip()
                else:
                    answer = str(answer_list).strip()
            elif isinstance(answers, list) and len(answers) > 0:
                answer = str(answers[0]).strip()
            else:
                answer = str(answers).strip()
            
            # 检查是否包含中文
            has_chinese = any('\u4e00' <= char <= '\u9fff' for char in question) or any('\u4e00' <= char <= '\u9fff' for char in answer)
            
            if question and answer and len(question) > 5 and len(answer) > 5 and has_chinese:
                entries.append({
                    "question": question[:200],
                    "answer": answer[:500],
                    "language": "zh",
                    "source": source_name,
                })
                count += 1
                continue
        
        # 3. 尝试文本对格式（语义相似度、推理等）
        if "sentence1" in item and "sentence2" in item:
            question = str(item.get("sentence1", "")).strip()
            answer = str(item.get("sentence2", "")).strip()
            
            has_chinese = any('\u4e00' <= char <= '\u9fff' for char in question) or any('\u4e00' <= char <= '\u9fff' for char in answer)
            
            if question and answer and len(question) > 5 and len(answer) > 5 and has_chinese:
                entries.append({
                    "question": question[:200],
                    "answer": answer[:500],
                    "language": "zh",
                    "source": source_name,
                })
                count += 1
                continue
        
        # 4. 尝试文本+标签格式（分类任务转换为问答）
        if "sentence" in item and "label" in item:
            question = str(item.get("sentence", "")).strip()
            label = str(item.get("label", "")).strip()
            
            has_chinese = any('\u4e00' <= char <= '\u9fff' for char in question)
            
            if question and has_chinese and len(question) > 5:
                # 将分类任务转换为问答
                answer = f"这是关于{label}的内容。" if label else "这是一个分类问题。"
                entries.append({
                    "question": question[:200],
                    "answer": answer[:500],
                    "language": "zh",
                    "source": source_name,
                })
                count += 1
                continue
    
    return entries


def main():
    """下载并处理大规模中文日常对话语料库。"""
    output_path = Path(__file__).parent.parent / "app" / "data" / "chinese_daily_corpus.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    all_entries = []
    
    # 尝试下载多个中文对话数据集
    datasets_to_try = [
        ("clue", "cmrc2018", 10000, process_generic_chinese),  # 中文阅读理解
        ("clue", "c3", 10000, process_generic_chinese),  # 中文阅读理解
        ("clue", "chid", 10000, process_generic_chinese),  # 中文阅读理解
    ]
    
    for ds_name, split_or_config, max_samples, processor in datasets_to_try:
        try:
            print(f"\n正在下载 {ds_name}...")
            
            if "/" in ds_name:
                # 格式: username/dataset_name
                if split_or_config in ["train", "validation", "test"]:
                    dataset = load_dataset(ds_name, split=split_or_config)
                else:
                    dataset = load_dataset(ds_name, split_or_config, split="train")
            elif split_or_config in ["train", "validation", "test"]:
                dataset = load_dataset(ds_name, split=split_or_config)
            else:
                # 有配置的
                dataset = load_dataset(ds_name, split_or_config, split="train")
            
            print(f"成功加载 {ds_name}，共 {len(dataset)} 条记录")
            print("正在处理数据...")
            
            if processor == process_generic_chinese:
                source_name = ds_name.split("/")[-1] if "/" in ds_name else ds_name
                entries = processor(dataset, max_samples, source_name)
            else:
                entries = processor(dataset, max_samples)
            
            all_entries.extend(entries)
            print(f"从 {ds_name} 提取了 {len(entries)} 条中文对话")
            
        except Exception as e:
            print(f"{ds_name} 下载/处理失败: {str(e)[:200]}")
            continue
    
    # 如果主要数据集都失败，尝试其他中文数据集
    if not all_entries or len(all_entries) < 5000:
        print("\n尝试其他中文数据集...")
        alternative_datasets = [
            ("clue", "drcd", 15000),  # 中文阅读理解
            ("clue", "tnews", 15000),  # 中文新闻分类（可以转换为对话）
            ("clue", "afqmc", 15000),  # 中文语义相似度
            ("clue", "iflytek", 15000),  # 中文应用分类
            ("clue", "ocnli", 15000),  # 中文自然语言推理
        ]
        
        for ds_name, config, max_samples in alternative_datasets:
            try:
                print(f"尝试 {ds_name}...")
                if config:
                    dataset = load_dataset(ds_name, config, split="train")
                else:
                    dataset = load_dataset(ds_name, split="train")
                
                print(f"成功加载 {ds_name}，共 {len(dataset)} 条记录")
                
                source_name = ds_name
                entries = process_generic_chinese(dataset, max_samples, source_name)
                all_entries.extend(entries)
                
                if len(entries) > 0:
                    print(f"从 {ds_name} 提取了 {len(entries)} 条中文对话")
                    break
                    
            except Exception as e:
                print(f"{ds_name} 失败: {str(e)[:200]}")
                continue
    
    if not all_entries:
        print("\n错误：无法下载任何中文数据集。")
        print("请检查网络连接或尝试手动下载数据集。")
        return
    
    # 去重
    print("\n正在去重...")
    seen = set()
    unique_entries = []
    for entry in all_entries:
        key = (entry["question"][:50], entry["language"])  # 使用前50个字符作为键
        if key not in seen:
            seen.add(key)
            unique_entries.append(entry)
    
    # 保存到文件
    print(f"\n正在保存到 {output_path}...")
    with output_path.open("w", encoding="utf-8") as f:
        for entry in unique_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    
    # 统计
    zh_count = sum(1 for x in unique_entries if x["language"] == "zh")
    en_count = sum(1 for x in unique_entries if x["language"] == "en")
    
    sources = {}
    for entry in unique_entries:
        source = entry.get("source", "unknown")
        sources[source] = sources.get(source, 0) + 1
    
    print(f"\n[OK] 成功生成 {len(unique_entries)} 条中文日常对话FAQ")
    print(f"   中文: {zh_count} 条")
    print(f"   英文: {en_count} 条")
    print("\n来源分布:")
    for source, count in sources.items():
        print(f"   {source}: {count:,} 条")


if __name__ == "__main__":
    main()

