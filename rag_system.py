#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
完整的RAG系统
包含数据持久化、加载和问答功能
"""

import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Any
import faiss
from sentence_transformers import SentenceTransformer
import torch

class RAGSystem:
    def __init__(self, model_path: str = "/root/autodl-tmp/embedding_models/BAAI/bge-base-zh-v1.5"):
        """
        初始化RAG系统
        
        Args:
            model_path: 嵌入模型路径
        """
        self.model_path = model_path
        self.embedding_model = None
        self.documents = []
        self.embeddings = None
        self.faiss_index = None
        self.id_map = []
        
    def load_embedding_model(self):
        """加载嵌入模型"""
        print(f"🔧 加载嵌入模型: {self.model_path}")
        self.embedding_model = SentenceTransformer(self.model_path, device='cuda' if torch.cuda.is_available() else 'cpu')
        print("✅ 嵌入模型加载完成")
    
    def load_documents_from_jsonl(self, jsonl_path: str):
        """从JSONL文件加载文档"""
        print(f"📖 加载文档: {jsonl_path}")
        
        documents = []
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                doc = json.loads(line.strip())
                documents.append(doc)
        
        self.documents = documents
        print(f"✅ 成功加载 {len(documents)} 个文档")
        return documents
    
    def create_embeddings(self, batch_size: int = 32):
        """为文档创建嵌入向量"""
        if not self.embedding_model:
            self.load_embedding_model()
        
        print("🔍 创建文档嵌入向量...")
        
        texts = [doc['text'] for doc in self.documents]
        embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_embeddings = self.embedding_model.encode(batch_texts, convert_to_tensor=True)
            embeddings.append(batch_embeddings.cpu().numpy())
        
        self.embeddings = np.vstack(embeddings)
        print(f"✅ 创建了 {self.embeddings.shape[0]} 个嵌入向量")
        
        return self.embeddings
    
    def build_faiss_index(self):
        """构建FAISS索引"""
        if self.embeddings is None:
            raise ValueError("请先创建嵌入向量")
        
        print("🔍 构建FAISS索引...")
        
        # 创建id_map
        self.id_map = []
        for i, doc in enumerate(self.documents):
            self.id_map.append({
                'id': i,
                'doc_id': doc['doc_id'],
                'text': doc['text'],
                'metadata': doc['metadata']
            })
        
        # 构建FAISS索引
        dimension = self.embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dimension)  # 内积索引，适用于余弦相似度
        self.faiss_index.add(self.embeddings.astype('float32'))
        
        print(f"✅ FAISS索引构建完成")
        
        return self.faiss_index
    
    def save_system(self, save_dir: str):
        """保存整个RAG系统"""
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        print(f"💾 保存RAG系统到: {save_path}")
        
        # 保存FAISS索引
        faiss.write_index(self.faiss_index, str(save_path / "faiss.index"))
        
        # 保存id_map
        with open(save_path / "id_map.json", 'w', encoding='utf-8') as f:
            json.dump(self.id_map, f, ensure_ascii=False, indent=2)
        
        # 保存嵌入模型路径
        with open(save_path / "model_path.txt", 'w', encoding='utf-8') as f:
            f.write(self.model_path)
        
        # 保存系统配置
        config = {
            'model_path': self.model_path,
            'num_documents': len(self.documents),
            'embedding_dimension': self.embeddings.shape[1] if self.embeddings is not None else None
        }
        with open(save_path / "config.json", 'w', encoding='utf-8') as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
        
        print("✅ RAG系统保存完成")
    
    def load_system(self, load_dir: str):
        """从保存的目录加载RAG系统"""
        load_path = Path(load_dir)
        
        print(f"📂 加载RAG系统从: {load_path}")
        
        # 加载FAISS索引
        self.faiss_index = faiss.read_index(str(load_path / "faiss.index"))
        
        # 加载id_map
        with open(load_path / "id_map.json", 'r', encoding='utf-8') as f:
            self.id_map = json.load(f)
        
        # 加载模型路径
        with open(load_path / "model_path.txt", 'r', encoding='utf-8') as f:
            self.model_path = f.read().strip()
        
        # 加载配置
        with open(load_path / "config.json", 'r', encoding='utf-8') as f:
            config = json.load(f)
        
        print(f"✅ RAG系统加载完成")
        print(f"   - 文档数量: {config['num_documents']}")
        print(f"   - 嵌入维度: {config['embedding_dimension']}")
        print(f"   - FAISS向量数: {self.faiss_index.ntotal}")
        
        return True
    
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """搜索相关文档"""
        if not self.embedding_model:
            self.load_embedding_model()
        
        if self.faiss_index is None:
            raise ValueError("请先构建或加载FAISS索引")
        
        # 编码查询
        query_embedding = self.embedding_model.encode([query], convert_to_tensor=True).cpu().numpy()
        
        # 搜索
        scores, indices = self.faiss_index.search(query_embedding.astype('float32'), top_k)
        
        # 返回结果
        results = []
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < len(self.id_map):
                result = {
                    'rank': i + 1,
                    'score': float(score),
                    'doc_id': self.id_map[idx]['doc_id'],
                    'text': self.id_map[idx]['text'],
                    'metadata': self.id_map[idx]['metadata']
                }
                results.append(result)
        
        return results
    
    def generate_answer(self, query: str, context: List[str], max_length: int = 500) -> str:
        """生成答案（这里使用简单的模板，您可以替换为实际的LLM调用）"""
        
        # 构建上下文
        context_text = "\n\n".join(context)
        
        # 简单的答案生成模板
        answer = f"根据检索到的医学知识，关于'{query}'的信息如下：\n\n"
        
        # 从上下文中提取相关信息
        for i, ctx in enumerate(context, 1):
            answer += f"{i}. {ctx[:200]}...\n\n"
        
        return answer[:max_length]
    
    def answer_question(self, query: str, top_k: int = 3) -> Dict[str, Any]:
        """完整的问答流程"""
        print(f"🤔 问题: {query}")
        
        # 1. 搜索相关文档
        search_results = self.search(query, top_k=top_k)
        
        if not search_results:
            return {
                'query': query,
                'answer': '抱歉，没有找到相关的医学知识。',
                'sources': [],
                'search_results': []
            }
        
        # 2. 提取上下文
        context = [result['text'] for result in search_results]
        
        # 3. 生成答案
        answer = self.generate_answer(query, context)
        
        # 4. 准备源文档信息
        sources = []
        for result in search_results:
            source = {
                'doc_id': result['doc_id'],
                'title': result['metadata'].get('title', ''),
                'num': result['metadata'].get('num', ''),
                'score': result['score'],
                'text_preview': result['text'][:200] + "..." if len(result['text']) > 200 else result['text']
            }
            sources.append(source)
        
        return {
            'query': query,
            'answer': answer,
            'sources': sources,
            'search_results': search_results
        }

def load_questions_from_txt(txt_path: str) -> List[str]:
    """从txt文件加载问题列表"""
    questions = []
    
    with open(txt_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):  # 跳过空行和注释
                questions.append(line)
    
    return questions

def batch_qa(rag_system: RAGSystem, questions: List[str], output_file: str = None):
    """批量问答"""
    print(f"🚀 开始批量问答，共 {len(questions)} 个问题")
    
    results = []
    
    for i, question in enumerate(questions, 1):
        print(f"\n--- 问题 {i}/{len(questions)} ---")
        
        try:
            result = rag_system.answer_question(question)
            results.append(result)
            
            print(f"✅ 问题: {question}")
            print(f"📝 答案: {result['answer'][:100]}...")
            
        except Exception as e:
            print(f"❌ 处理问题失败: {e}")
            results.append({
                'query': question,
                'answer': f'处理失败: {str(e)}',
                'sources': [],
                'search_results': []
            })
    
    # 保存结果
    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\n💾 结果已保存到: {output_file}")
    
    return results

def main():
    """主函数 - 演示完整流程"""
    
    # 1. 初始化RAG系统
    rag = RAGSystem()
    
    # 2. 检查是否已有保存的系统
    save_dir = "data/artifacts/rag_system"
    
    if Path(save_dir).exists():
        print("📂 发现已保存的RAG系统，正在加载...")
        rag.load_system(save_dir)
    else:
        print("🔧 构建新的RAG系统...")
        
        # 加载文档
        rag.load_documents_from_jsonl("data/artifacts/documents_llamaindex.jsonl")
        
        # 创建嵌入向量
        rag.create_embeddings()
        
        # 构建FAISS索引
        rag.build_faiss_index()
        
        # 保存系统
        rag.save_system(save_dir)
    
    # 3. 测试单个问题
    print("\n🧪 测试单个问题:")
    test_question = "什么是感冒？"
    result = rag.answer_question(test_question)
    
    print(f"问题: {result['query']}")
    print(f"答案: {result['answer']}")
    
    # 4. 批量问答（如果有问题文件）
    questions_file = "data/questions.txt"
    if Path(questions_file).exists():
        print(f"\n📋 从文件加载问题: {questions_file}")
        questions = load_questions_from_txt(questions_file)
        
        if questions:
            output_file = "data/qa_results.json"
            batch_qa(rag, questions, output_file)
        else:
            print("❌ 问题文件为空")
    else:
        print(f"\n📝 未找到问题文件: {questions_file}")
        print("您可以创建此文件，每行一个问题")

if __name__ == "__main__":
    main()
