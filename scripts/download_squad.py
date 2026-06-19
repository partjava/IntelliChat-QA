"""
下载 SQuAD 数据集
Stanford Question Answering Dataset - 10万+ 问答对
"""

import json
import requests
from pathlib import Path
from tqdm import tqdm

def download_squad():
    """下载 SQuAD v1.1 数据集"""
    
    print("=" * 70)
    print("SQuAD 数据集下载器")
    print("Stanford Question Answering Dataset v1.1")
    print("=" * 70)
    
    # 配置路径
    DATA_DIR = Path(__file__).parent.parent / "app" / "data"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE = DATA_DIR / "squad_corpus.jsonl"
    
    # SQuAD v1.1 官方下载链接
    urls = {
        'train': 'https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json',
        'dev': 'https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json'
    }
    
    qa_pairs = []
    
    for split, url in urls.items():
        print(f"\n📥 下载 {split} 集...")
        print(f"   URL: {url}")
        
        try:
            # 下载数据
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            data = response.json()
            
            print(f"✅ 下载成功")
            print(f"🔄 处理 {split} 集...")
            
            # 提取问答对
            for article in tqdm(data['data'], desc="处理文章"):
                for paragraph in article['paragraphs']:
                    context = paragraph['context']
                    
                    for qa in paragraph['qas']:
                        question = qa['question']
                        
                        # SQuAD 的答案是从上下文中抽取的
                        if qa['answers']:
                            answer = qa['answers'][0]['text']
                            
                            qa_pairs.append({
                                "question": question,
                                "answer": answer,
                                "context": context[:300] + "..." if len(context) > 300 else context,
                                "language": "en",
                                "source": "squad",
                                "split": split
                            })
            
            print(f"   已提取 {len(qa_pairs)} 个问答对")
            
        except requests.exceptions.RequestException as e:
            print(f"❌ 下载失败: {e}")
            print(f"   请检查网络连接或手动下载: {url}")
            continue
        except Exception as e:
            print(f"❌ 处理失败: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    if not qa_pairs:
        print("\n❌ 没有提取到任何问答对")
        return False
    
    print(f"\n✅ 总共提取 {len(qa_pairs)} 个问答对")
    
    # 保存
    print(f"\n💾 保存到 {OUTPUT_FILE}...")
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        for qa in qa_pairs:
            f.write(json.dumps(qa, ensure_ascii=False) + '\n')
    
    file_size_mb = OUTPUT_FILE.stat().st_size / 1024 / 1024
    print(f"\n🎉 完成！")
    print(f"   文件: {OUTPUT_FILE}")
    print(f"   大小: {file_size_mb:.2f} MB")
    print(f"   问答对数: {len(qa_pairs)}")
    
    # 统计
    train_count = sum(1 for qa in qa_pairs if qa['split'] == 'train')
    dev_count = sum(1 for qa in qa_pairs if qa['split'] == 'dev')
    
    print(f"\n📊 数据分布:")
    print(f"   - 训练集: {train_count} 个")
    print(f"   - 验证集: {dev_count} 个")
    
    # 显示示例
    print("\n📝 数据示例:")
    for i, qa in enumerate(qa_pairs[:3], 1):
        print(f"\n--- 示例 {i} ---")
        print(f"Q: {qa['question']}")
        print(f"A: {qa['answer']}")
        print(f"上下文: {qa['context'][:100]}...")
    
    print("\n💡 关于 SQuAD:")
    print("   - 来自斯坦福大学的权威数据集")
    print("   - 基于维基百科文章的阅读理解")
    print("   - 被广泛用于 NLP 研究和评测")
    print("   - 答案都是从原文中抽取的片段")
    
    return True

if __name__ == "__main__":
    try:
        download_squad()
    except KeyboardInterrupt:
        print("\n\n⚠️  下载已取消")
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()
