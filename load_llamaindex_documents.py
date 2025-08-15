#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LlamaIndex Document Nodes 加载示例
展示如何加载rag_build_pipeline.py生成的document nodes
"""

import json
from pathlib import Path
from typing import List, Dict, Any
from llama_index.core import Document, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

def load_llamaindex_documents(json_path: str) -> List[Document]:
    """从JSON文件加载LlamaIndex Document对象"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    documents = []
    for item in data:
        # 创建LlamaIndex Document对象
        doc = Document(
            text=item["text"],
            doc_id=item["doc_id"],
            metadata=item["metadata"]
        )
        documents.append(doc)
    
    return documents

def load_llamaindex_documents_jsonl(jsonl_path: str) -> List[Document]:
    """从JSONL文件加载LlamaIndex Document对象"""
    documents = []
    
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                doc = Document(
                    text=item["text"],
                    doc_id=item["doc_id"],
                    metadata=item["metadata"]
                )
                documents.append(doc)
    # print(documents[:2])
    return documents

def create_vector_index(documents: List[Document], embed_model_name: str = "BAAI/bge-base-zh-v1.5"):
    """使用Document对象创建向量索引"""
    # 初始化嵌入模型
    embed_model = HuggingFaceEmbedding(model_name=embed_model_name)
    
    # 创建向量索引
    index = VectorStoreIndex.from_documents(
        documents,
        embed_model=embed_model,
        show_progress=True
    )
    
    return index

def main():
    """主函数示例"""
    # 示例路径（请根据实际情况修改）
    artifacts_dir = Path("data/artifacts")
    
    # 加载方式1：从JSON文件加载
    json_path = artifacts_dir / "documents_llamaindex.json"
    if json_path.exists():
        print(f"📖 从JSON文件加载: {json_path}")
        documents = load_llamaindex_documents(str(json_path))
        print(f"✅ 成功加载 {len(documents)} 个documents")
        
        # 显示前几个document的信息
        for i, doc in enumerate(documents[:3]):
            print(f"\n--- Document {i+1} ---")
            print(doc)
            print(f"ID: {doc.doc_id}")
            print(f"Text长度: {len(doc.text)} 字符")
            print(f"Metadata: {doc.metadata}")
            print(f"Text预览: {doc.text}...")
    
    # 加载方式2：从JSONL文件加载
    jsonl_path = artifacts_dir / "documents_llamaindex.jsonl"
    if jsonl_path.exists():
        print(f"\n📖 从JSONL文件加载: {jsonl_path}")
        documents = load_llamaindex_documents_jsonl(str(jsonl_path))
        print(f"✅ 成功加载 {len(documents)} 个documents")
    
    # 示例：创建向量索引（需要安装llama-index-embeddings-huggingface）
    try:
        print(f"\n🔍 创建向量索引...")
        index = create_vector_index(documents)
        print(f"✅ 向量索引创建成功")
        
        # 示例查询
        query_engine = index.as_query_engine()
        response = query_engine.query("请介绍一下这个文档的主要内容")
        print(f"\n🔍 查询结果: {response}")
        
    except ImportError:
        print("⚠️  需要安装 llama-index-embeddings-huggingface 来创建向量索引")
        print("安装命令: pip install llama-index-embeddings-huggingface")
    except Exception as e:
        print(f"❌ 创建向量索引时出错: {e}")

if __name__ == "__main__":
    main()
