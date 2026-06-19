"""下载更多专门的日常对话数据集。"""

from __future__ import annotations

import json
from pathlib import Path

try:
    from datasets import load_dataset
except ImportError:
    print("请先安装 datasets: pip install datasets")
    exit(1)


def process_dialog_dataset(dataset, max_samples=20000, source_name="daily_dialog"):
    """处理对话数据集，提取真正的日常对话。"""
    entries = []
    count = 0
    
    for item in dataset:
        if count >= max_samples:
            break
        
        # 尝试多种对话格式
        dialog_data = None
        
        # 1. 直接是对话列表
        for key in ["dialog", "dialogue", "conversation", "messages", "utterances"]:
            if key in item:
                dialog_data = item[key]
                break
        
        # 2. 如果是字典，尝试找对话字段
        if not dialog_data and isinstance(item, dict):
            for key in item.keys():
                if any(word in key.lower() for word in ["dialog", "dialogue", "conv", "message", "utterance"]):
                    dialog_data = item[key]
                    break
        
        if dialog_data and isinstance(dialog_data, list) and len(dialog_data) >= 2:
            # 提取对话对
            for i in range(len(dialog_data) - 1):
                question = str(dialog_data[i]).strip()
                answer = str(dialog_data[i + 1]).strip()
                
                # 过滤太短或太长的
                if question and answer and 5 < len(question) < 200 and 5 < len(answer) < 500:
                    # 检测语言
                    has_chinese = any('\u4e00' <= char <= '\u9fff' for char in question + answer)
                    lang = "zh" if has_chinese else "en"
                    
                    entries.append({
                        "question": question[:200],
                        "answer": answer[:500],
                        "language": lang,
                        "source": source_name,
                    })
                    count += 1
                    if count >= max_samples:
                        break
    
    return entries


def main():
    """下载更多日常对话数据集。"""
    output_path = Path(__file__).parent.parent / "app" / "data" / "more_daily_dialog.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    all_entries = []
    
    # 尝试多个日常对话数据集
    datasets_to_try = [
        ("daily_dialog", "train", 20000, "daily_dialog"),
        ("bavard/personachat_truecased", "train", 20000, "personachat"),
        ("conv_ai_2", "train", 20000, "convai2"),
        ("blended_skill_talk", "train", 20000, "blended_skill"),
    ]
    
    for ds_name, split, max_samples, source_name in datasets_to_try:
        try:
            print(f"\n正在下载 {ds_name}...")
            
            if "/" in ds_name:
                dataset = load_dataset(ds_name, split=split)
            else:
                dataset = load_dataset(ds_name, split=split)
            
            print(f"成功加载 {ds_name}，共 {len(dataset)} 条记录")
            print("正在处理数据...")
            
            entries = process_dialog_dataset(dataset, max_samples, source_name)
            all_entries.extend(entries)
            print(f"从 {ds_name} 提取了 {len(entries)} 条日常对话")
            
        except Exception as e:
            print(f"{ds_name} 下载/处理失败: {str(e)[:200]}")
            continue
    
    if not all_entries:
        print("\n所有数据集下载失败，尝试其他选项...")
        # 尝试其他可能的数据集
        alternative = [
            ("multi_woz", "train", 20000),
            ("taskmaster", "train", 20000),
        ]
        
        for ds_name, split, max_samples in alternative:
            try:
                print(f"尝试 {ds_name}...")
                dataset = load_dataset(ds_name, split=split)
                print(f"成功加载 {ds_name}")
                
                entries = process_dialog_dataset(dataset, max_samples, ds_name)
                all_entries.extend(entries)
                
                if len(entries) > 0:
                    print(f"从 {ds_name} 提取了 {len(entries)} 条对话")
                    break
            except Exception as e:
                print(f"{ds_name} 失败: {str(e)[:200]}")
                continue
    
    if not all_entries:
        print("\n错误：无法下载任何日常对话数据集。")
        return
    
    # 去重
    print("\n正在去重...")
    seen = set()
    unique_entries = []
    for entry in all_entries:
        key = (entry["question"][:50], entry["language"])
        if key not in seen:
            seen.add(key)
            unique_entries.append(entry)
    
    # 保存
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
    
    print(f"\n[OK] 成功生成 {len(unique_entries)} 条日常对话")
    print(f"   中文: {zh_count} 条")
    print(f"   英文: {en_count} 条")
    print("\n来源分布:")
    for source, count in sources.items():
        print(f"   {source}: {count:,} 条")


if __name__ == "__main__":
    main()

