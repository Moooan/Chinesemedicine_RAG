#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
验证LlamaIndex Document格式的数据
"""

import json
from pathlib import Path

def verify_llamaindex_documents():
    """验证LlamaIndex Document格式的数据"""
    
    # 检查文件是否存在
    jsonl_path = Path("data/artifacts/documents_llamaindex.jsonl")
    json_path = Path("data/artifacts/documents_llamaindex.json")
    
    print("🔍 验证LlamaIndex Document格式数据...")
    
    # 验证JSONL文件
    if jsonl_path.exists():
        print(f"✅ 找到JSONL文件: {jsonl_path}")
        
        # 读取前几个文档进行验证
        documents = []
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if i >= 5:  # 只读取前5个文档
                    break
                doc = json.loads(line.strip())
                documents.append(doc)
        
        print(f"📊 成功解析 {len(documents)} 个文档")
        
        # 验证文档格式
        for i, doc in enumerate(documents):
            print(f"\n--- Document {i+1} ---")
            print(f"ID: {doc.get('doc_id', 'N/A')}")
            print(f"Text长度: {len(doc.get('text', ''))} 字符")
            print(f"Metadata: {doc.get('metadata', {})}")
            
            # 显示文本预览
            text = doc.get('text', '')
            preview = text[:200] + "..." if len(text) > 200 else text
            print(f"Text预览: {preview}")
            
            # 验证必要字段
            required_fields = ['text', 'doc_id', 'metadata']
            missing_fields = [field for field in required_fields if field not in doc]
            if missing_fields:
                print(f"❌ 缺少必要字段: {missing_fields}")
            else:
                print("✅ 文档格式正确")
    
    else:
        print(f"❌ 未找到JSONL文件: {jsonl_path}")
    
    # 验证JSON文件
    if json_path.exists():
        print(f"\n✅ 找到JSON文件: {json_path}")
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            print(f"📊 JSON文件包含 {len(data)} 个文档")
        except Exception as e:
            print(f"❌ JSON文件解析失败: {e}")
    else:
        print(f"❌ 未找到JSON文件: {json_path}")

if __name__ == "__main__":
    verify_llamaindex_documents()
