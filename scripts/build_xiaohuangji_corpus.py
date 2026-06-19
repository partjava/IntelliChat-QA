"""下载并处理小黄鸡语料库（50万+中文对话）。"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from urllib.request import urlretrieve
import zipfile

try:
    import requests
except ImportError:
    print("请先安装 requests: pip install requests")
    exit(1)


def download_from_github():
    """从GitHub下载小黄鸡语料库。"""
    repo_url = "https://github.com/candlewill/Dialog_Corpus"
    temp_dir = Path(tempfile.gettempdir()) / "xiaohuangji_download"
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    print("正在从GitHub下载小黄鸡语料库...")
    print(f"仓库地址: {repo_url}")
    
    # 尝试直接下载文件（如果GitHub提供raw链接）
    # 或者使用git clone
    data_file = temp_dir / "xiaohuangji50w_nofenci.conv"
    
    if not data_file.exists():
        print("\n方法1: 尝试使用git clone...")
        try:
            if (temp_dir / "Dialog_Corpus").exists():
                print("目录已存在，跳过clone")
            else:
                subprocess.run(
                    ["git", "clone", "--depth", "1", repo_url, str(temp_dir / "Dialog_Corpus")],
                    check=True,
                    timeout=300,
                )
            print("Git clone 成功")
        except Exception as e:
            print(f"Git clone 失败: {e}")
            print("\n方法2: 尝试直接下载文件...")
            # 尝试直接下载常见的数据文件
            possible_files = [
                "xiaohuangji50w_nofenci.conv",
                "xiaohuangji50w_fenci.conv",
                "xiaohuangji50w.txt",
            ]
            
            for filename in possible_files:
                try:
                    url = f"https://raw.githubusercontent.com/candlewill/Dialog_Corpus/master/{filename}"
                    print(f"尝试下载: {url}")
                    filepath = temp_dir / filename
                    urlretrieve(url, filepath)
                    if filepath.exists() and filepath.stat().st_size > 0:
                        print(f"成功下载: {filename}")
                        data_file = filepath
                        break
                except Exception as e:
                    print(f"下载 {filename} 失败: {e}")
                    continue
    
    # 查找数据文件
    if (temp_dir / "Dialog_Corpus").exists():
        dialog_dir = temp_dir / "Dialog_Corpus"
        # 先解压zip文件
        for zip_file in dialog_dir.glob("*.zip"):
            print(f"发现压缩文件: {zip_file}")
            extract_dir = dialog_dir / zip_file.stem
            extract_dir.mkdir(exist_ok=True)
            try:
                with zipfile.ZipFile(zip_file, 'r') as zip_ref:
                    zip_ref.extractall(extract_dir)
                print(f"解压成功到: {extract_dir}")
            except Exception as e:
                print(f"解压失败: {e}")
        
        # 查找可能的文件（包括解压后的），优先选择小黄鸡文件
        xiaohuangji_files = list(dialog_dir.rglob("*xiaohuangji*.conv"))
        if xiaohuangji_files:
            # 优先选择未分词版本（通常更大更完整）
            nofenci = [f for f in xiaohuangji_files if "nofenci" in f.name]
            if nofenci:
                data_file = max(nofenci, key=lambda f: f.stat().st_size)
            else:
                data_file = max(xiaohuangji_files, key=lambda f: f.stat().st_size)
            print(f"找到小黄鸡数据文件: {data_file}")
        else:
            # 如果没有找到小黄鸡文件，查找其他conv文件
            for pattern in ["*.conv", "*.txt"]:
                files = list(dialog_dir.rglob(pattern))
                if files:
                    data_file = max(files, key=lambda f: f.stat().st_size)
                    print(f"找到数据文件: {data_file}")
                    break
    
    if not data_file.exists():
        print("\n错误: 无法下载数据文件")
        print("请手动下载小黄鸡语料库:")
        print("1. 访问: https://github.com/candlewill/Dialog_Corpus")
        print("2. 下载 xiaohuangji50w_nofenci.conv 或 xiaohuangji50w_fenci.conv")
        print("3. 将文件放在临时目录或指定路径")
        return None
    
    return data_file


def process_xiaohuangji_file(file_path: Path, max_samples=None):
    """处理小黄鸡语料库文件。"""
    entries = []
    count = 0
    
    print(f"\n正在处理文件: {file_path}")
    print(f"文件大小: {file_path.stat().st_size / 1024 / 1024:.2f} MB")
    
    # 尝试多种编码
    encodings = ["utf-8", "gbk", "gb2312", "gb18030", "latin1"]
    file_content = None
    
    for encoding in encodings:
        try:
            with file_path.open("r", encoding=encoding, errors="ignore") as f:
                # 读取前几行测试
                test_lines = [f.readline() for _ in range(5)]
                # 检查是否包含中文字符
                has_chinese = any(any('\u4e00' <= char <= '\u9fff' for char in line) for line in test_lines)
                if has_chinese or encoding == "utf-8":
                    # 重新读取整个文件
                    f.seek(0)
                    file_content = f.readlines()
                    print(f"使用编码: {encoding}")
                    break
        except Exception as e:
            continue
    
    if not file_content:
        print("错误: 无法读取文件")
        return entries
    
    # 小黄鸡语料库格式：E表示对话结束，M表示消息，每两行M组成一个问答对
    question = None
    for line_num, line in enumerate(file_content, 1):
        if max_samples and count >= max_samples:
            break
        
        line = line.strip()
        if not line:
            continue
        
        # 处理格式：M 消息内容
        if line.startswith("M "):
            message = line[2:].strip()  # 去掉 "M " 前缀
            
            if not message:
                continue
            
            # 检查是否包含中文
            has_chinese = any('\u4e00' <= char <= '\u9fff' for char in message)
            if not has_chinese:
                continue
            
            # 如果还没有问题，这是问题
            if question is None:
                if 5 < len(message) < 200:
                    question = message
            else:
                # 这是回答
                if 5 < len(message) < 500:
                    answer = message
                    # 保存问答对
                    entries.append({
                        "question": question[:200],
                        "answer": answer[:500],
                        "language": "zh",
                        "source": "xiaohuangji",
                    })
                    count += 1
                    question = None  # 重置
                    
                    if count % 10000 == 0:
                        print(f"已处理 {count:,} 条...")
                else:
                    # 回答不符合要求，重置问题
                    question = None
        
        # E 表示对话结束，重置问题
        elif line.startswith("E"):
            question = None
        
        # 如果格式不对，尝试其他解析方式（兼容其他格式）
        elif len(line) > 10 and not line.startswith(("M ", "E")):
            # 尝试分隔符格式
            parts = None
            if "\t" in line:
                parts = line.split("\t", 1)
            elif "|" in line:
                parts = line.split("|", 1)
            elif "::" in line:
                parts = line.split("::", 1)
            elif "：" in line:
                parts = line.split("：", 1)
            elif ":" in line:
                parts = line.split(":", 1)
            
            if parts and len(parts) >= 2:
                q = parts[0].strip()
                a = parts[1].strip()
                
                if q and a and 5 < len(q) < 200 and 5 < len(a) < 500:
                    has_chinese = any('\u4e00' <= char <= '\u9fff' for char in q + a)
                    if has_chinese:
                        entries.append({
                            "question": q[:200],
                            "answer": a[:500],
                            "language": "zh",
                            "source": "xiaohuangji",
                        })
                        count += 1
                        if count % 10000 == 0:
                            print(f"已处理 {count:,} 条...")
    
    return entries


def main():
    """下载并处理小黄鸡语料库。"""
    output_path = Path(__file__).parent.parent / "app" / "data" / "xiaohuangji_corpus.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 下载数据
    data_file = download_from_github()
    
    if not data_file:
        print("\n提示: 如果自动下载失败，可以:")
        print("1. 手动下载文件到临时目录")
        print("2. 或修改脚本指定本地文件路径")
        return
    
    # 处理全部数据（小黄鸡语料库有50万+条，全部处理）
    print(f"\n开始处理全部数据（无限制）...")
    entries = process_xiaohuangji_file(data_file, max_samples=None)
    
    if not entries:
        print("\n错误: 无法处理数据文件")
        print("请检查文件格式是否正确")
        return
    
    # 去重
    print("\n正在去重...")
    seen = set()
    unique_entries = []
    for entry in entries:
        key = (entry["question"][:50], entry["answer"][:50])
        if key not in seen:
            seen.add(key)
            unique_entries.append(entry)
    
    # 保存
    print(f"\n正在保存到 {output_path}...")
    with output_path.open("w", encoding="utf-8") as f:
        for entry in unique_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    
    print(f"\n[OK] 成功生成 {len(unique_entries):,} 条小黄鸡对话")
    print(f"   全部为中文对话")
    print(f"   文件大小: {output_path.stat().st_size / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    main()

