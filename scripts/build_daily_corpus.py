"""从 Hugging Face 下载大规模日常对话语料库。"""

from __future__ import annotations

import json
from pathlib import Path

try:
    from datasets import load_dataset
except ImportError:
    print("请先安装 datasets: pip install datasets")
    exit(1)


def process_dailydialog(dataset, max_samples=10000):
    """处理 DailyDialog 数据集。"""
    entries = []
    count = 0
    
    for item in dataset:
        if count >= max_samples:
            break
        
        # DailyDialog 的结构通常是 dialogue 字段包含对话列表
        if "dialog" in item:
            dialog = item["dialog"]
            if isinstance(dialog, list) and len(dialog) >= 2:
                # 将对话转换为问答对
                for i in range(len(dialog) - 1):
                    question = dialog[i].strip()
                    answer = dialog[i + 1].strip()
                    
                    if question and answer and len(question) > 5 and len(answer) > 5:
                        # 简单判断语言（包含中文就是中文）
                        has_chinese = any('\u4e00' <= char <= '\u9fff' for char in question)
                        lang = "zh" if has_chinese else "en"
                        
                        entries.append({
                            "question": question[:200],
                            "answer": answer[:500],
                            "language": lang,
                            "source": "dailydialog",
                        })
                        count += 1
                        if count >= max_samples:
                            break
        elif "dialogue" in item:
            # 另一种可能的字段名
            dialog = item["dialogue"]
            if isinstance(dialog, list) and len(dialog) >= 2:
                for i in range(len(dialog) - 1):
                    question = dialog[i].strip()
                    answer = dialog[i + 1].strip()
                    
                    if question and answer and len(question) > 5 and len(answer) > 5:
                        has_chinese = any('\u4e00' <= char <= '\u9fff' for char in question)
                        lang = "zh" if has_chinese else "en"
                        
                        entries.append({
                            "question": question[:200],
                            "answer": answer[:500],
                            "language": lang,
                            "source": "dailydialog",
                        })
                        count += 1
                        if count >= max_samples:
                            break
    
    return entries


def process_personachat(dataset, max_samples=10000):
    """处理 PersonaChat 数据集。"""
    entries = []
    count = 0
    
    for item in dataset:
        if count >= max_samples:
            break
        
        if "history" in item and "candidates" in item:
            history = item["history"]
            candidates = item["candidates"]
            
            if history and candidates:
                # 使用历史对话的最后一句作为问题
                question = history[-1] if isinstance(history, list) else str(history)
                # 使用第一个候选作为答案
                answer = candidates[0] if isinstance(candidates, list) else str(candidates)
                
                if question and answer and len(question) > 5 and len(answer) > 5:
                    entries.append({
                        "question": question[:200],
                        "answer": answer[:500],
                        "language": "en",  # PersonaChat 主要是英文
                        "source": "personachat",
                    })
                    count += 1
        elif "persona" in item and "utterances" in item:
            # 另一种格式
            utterances = item["utterances"]
            if isinstance(utterances, list) and len(utterances) >= 2:
                for i in range(len(utterances) - 1):
                    question = str(utterances[i]).strip()
                    answer = str(utterances[i + 1]).strip()
                    
                    if question and answer and len(question) > 5 and len(answer) > 5:
                        entries.append({
                            "question": question[:200],
                            "answer": answer[:500],
                            "language": "en",
                            "source": "personachat",
                        })
                        count += 1
                        if count >= max_samples:
                            break
    
    return entries


def process_opensubtitles(dataset, max_samples=10000):
    """处理 OpenSubtitles 数据集（电影字幕，日常对话风格）。"""
    entries = []
    count = 0
    
    for item in dataset:
        if count >= max_samples:
            break
        
        # OpenSubtitles 可能有多种格式
        if "translation" in item:
            trans = item["translation"]
            if isinstance(trans, dict):
                en_text = trans.get("en", "")
                zh_text = trans.get("zh", "") or trans.get("zh-cn", "")
                
                if en_text and len(en_text) > 10:
                    entries.append({
                        "question": en_text[:200],
                        "answer": en_text[:500],
                        "language": "en",
                        "source": "opensubtitles",
                    })
                    count += 1
                
                if zh_text and len(zh_text) > 10:
                    entries.append({
                        "question": zh_text[:200],
                        "answer": zh_text[:500],
                        "language": "zh",
                        "source": "opensubtitles",
                    })
                    count += 1
        elif "en" in item and "zh" in item:
            en_text = item.get("en", "")
            zh_text = item.get("zh", "")
            
            if en_text and len(en_text) > 10:
                entries.append({
                    "question": en_text[:200],
                    "answer": en_text[:500],
                    "language": "en",
                    "source": "opensubtitles",
                })
                count += 1
            
            if zh_text and len(zh_text) > 10:
                entries.append({
                    "question": zh_text[:200],
                    "answer": zh_text[:500],
                    "language": "zh",
                    "source": "opensubtitles",
                })
                count += 1
    
    return entries


def main():
    """下载并处理大规模日常对话语料库。"""
    output_path = Path(__file__).parent.parent / "app" / "data" / "daily_corpus.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    all_entries = []
    
    # 尝试下载多个数据集（大幅增加下载量）
    datasets_to_try = [
        ("daily_dialog", "train", 10000, process_dailydialog),
        ("bavard/personachat_truecased", "train", 10000, process_personachat),
        ("opus", "opensubtitles", 10000, process_opensubtitles),
    ]
    
    for ds_name, split_or_config, max_samples, processor in datasets_to_try:
        try:
            print(f"\n正在下载 {ds_name}...")
            if "/" in ds_name:
                # 格式: username/dataset_name
                dataset = load_dataset(ds_name, split=split_or_config)
            elif split_or_config in ["train", "validation", "test"]:
                dataset = load_dataset(ds_name, split=split_or_config)
            else:
                # 有配置的
                dataset = load_dataset(ds_name, split_or_config, split="train")
            
            print(f"成功加载 {ds_name}，共 {len(dataset)} 条记录")
            print("正在处理数据...")
            
            entries = processor(dataset, max_samples)
            all_entries.extend(entries)
            print(f"从 {ds_name} 提取了 {len(entries)} 条对话")
            
        except Exception as e:
            print(f"{ds_name} 下载/处理失败: {str(e)[:200]}")
            continue
    
    # 如果主要数据集都失败，尝试其他选项
    if not all_entries:
        print("\n尝试其他数据集...")
        alternative_datasets = [
            ("blended_skill_talk", "train", 15000),  # 大幅增加
            ("facebook/empathetic_dialogues", "train", 10000),
            ("squad", "train", 10000),  # 问答数据集
        ]
        
        for ds_name, split, max_samples in alternative_datasets:
            try:
                print(f"尝试 {ds_name}...")
                dataset = load_dataset(ds_name, split=split)
                print(f"成功加载 {ds_name}，共 {len(dataset)} 条记录")
                
                count = 0
                for item in dataset:
                    if count >= max_samples:
                        break
                    
                    # blended_skill_talk 的特殊处理
                    if ds_name == "blended_skill_talk":
                        # 使用 previous_utterance 和 free_messages
                        if "previous_utterance" in item and "free_messages" in item:
                            prev = item["previous_utterance"]
                            free_msgs = item["free_messages"]
                            
                            if isinstance(prev, list) and len(prev) >= 1:
                                question = prev[-1].strip() if isinstance(prev[-1], str) else str(prev[-1]).strip()
                                
                                if isinstance(free_msgs, list) and len(free_msgs) > 0:
                                    for answer in free_msgs:
                                        answer = answer.strip() if isinstance(answer, str) else str(answer).strip()
                                        
                                        if question and answer and len(question) > 5 and len(answer) > 5:
                                            all_entries.append({
                                                "question": question[:200],
                                                "answer": answer[:500],
                                                "language": "en",
                                                "source": ds_name,
                                            })
                                            count += 1
                                            if count >= max_samples:
                                                break
                                            # 使用第一条消息作为下一个问题的上下文
                                            question = answer
                    
                    # empathetic_dialogues 处理
                    elif ds_name == "facebook/empathetic_dialogues":
                        if "utterance" in item and "context" in item:
                            question = item.get("context", "").strip()
                            answer = item.get("utterance", "").strip()
                            
                            if question and answer and len(question) > 5 and len(answer) > 5:
                                all_entries.append({
                                    "question": question[:200],
                                    "answer": answer[:500],
                                    "language": "en",
                                    "source": "empathetic_dialogues",
                                })
                                count += 1
                    
                    # squad 问答数据集处理
                    elif ds_name == "squad":
                        if "question" in item and "answers" in item:
                            question = item.get("question", "").strip()
                            answers = item.get("answers", {})
                            if isinstance(answers, dict) and "text" in answers:
                                answer_list = answers["text"]
                                if isinstance(answer_list, list) and len(answer_list) > 0:
                                    answer = answer_list[0].strip()
                                    
                                    if question and answer and len(question) > 5 and len(answer) > 5:
                                        all_entries.append({
                                            "question": question[:200],
                                            "answer": answer[:500],
                                            "language": "en",
                                            "source": "squad",
                                        })
                                        count += 1
                    
                    # 通用处理逻辑（其他数据集）
                    else:
                        for key in ["dialog", "dialogue", "conversation", "history", "messages"]:
                            if key in item:
                                data = item[key]
                                if isinstance(data, list) and len(data) >= 2:
                                    question = str(data[0]).strip()
                                    answer = str(data[1]).strip()
                                    
                                    if question and answer and len(question) > 5 and len(answer) > 5:
                                        has_chinese = any('\u4e00' <= char <= '\u9fff' for char in question)
                                        lang = "zh" if has_chinese else "en"
                                        
                                        all_entries.append({
                                            "question": question[:200],
                                            "answer": answer[:500],
                                            "language": lang,
                                            "source": ds_name,
                                        })
                                        count += 1
                                        if count >= max_samples:
                                            break
                                    break
                
                if count > 0:
                    print(f"从 {ds_name} 提取了 {count} 条对话")
                    
            except Exception as e:
                print(f"{ds_name} 失败: {str(e)[:200]}")
                import traceback
                traceback.print_exc()
                continue
    
    if not all_entries:
        print("\n错误：无法下载任何数据集。")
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
    
    print(f"\n[OK] 成功生成 {len(unique_entries)} 条日常对话FAQ")
    print(f"   中文: {zh_count} 条")
    print(f"   英文: {en_count} 条")
    print("\n来源分布:")
    for source, count in sources.items():
        print(f"   {source}: {count} 条")


if __name__ == "__main__":
    main()

