# ZY-RAG: 医学知识检索问答系统

一个基于RAG（Retrieval-Augmented Generation）的医学知识检索问答系统，支持多种框架和模型。

## 🚀 项目特性

- **多框架支持**: 支持 LlamaIndex 和 LangChain 两种主流RAG框架
- **多模型支持**: 支持本地模型（Qwen2.5-7B-Instruct）和VLLM服务
- **医学知识库**: 包含丰富的医学术语和疾病知识
- **高效检索**: 基于BGE嵌入模型的语义检索
- **批量问答**: 支持从文件批量加载问题进行问答

## 📁 项目结构

```
zy_rag/
├── data/
│   ├── artifacts/                 # 生成的索引和文档
│   │   ├── documents_llamaindex.jsonl  # LlamaIndex格式文档
│   │   ├── documents_llamaindex.json   # JSON格式文档
│   │   ├── faiss.index              # FAISS向量索引
│   │   ├── id_map.json             # 文档ID映射
│   │   └── chunk_quality_report.txt # 分块质量报告
│   ├── processed/                  # 处理后的原始数据
│   │   └── chunks.jsonl           # 原始分块数据
│   └── questions.txt              # 测试问题列表
├── rag.ipynb                      # LlamaIndex版本主程序
├── rag_build_pipeline.py          # 数据预处理和索引构建
├── verify_llamaindex_data.py      # 数据验证脚本
└── README.md                      # 项目说明文档
```

## 🛠️ 环境要求

### 基础环境
- Python 3.8+
- CUDA 11.8+ (GPU加速)
- 16GB+ RAM
- 20GB+ 可用磁盘空间

### 主要依赖
```bash
# 核心依赖
pip install llama-index-core llama-index-embeddings-huggingface
pip install langchain langchain-openai langchain-community
pip install sentence-transformers faiss-cpu
pip install torch transformers

# 可选依赖（用于VLLM服务）
pip install vllm bitsandbytes
```

## 📖 快速开始

### 1. 环境准备

```bash
# 克隆项目
git clone <your-repo-url>
cd zy_rag

# 创建虚拟环境
conda create -n zy_rag python=3.8
conda activate zy_rag

# 安装依赖
pip install -r requirements.txt
```

### 2. 数据预处理

```bash
# 运行数据预处理和索引构建
python rag_build_pipeline.py \
  --data data/processed/chunks.jsonl \
  --out_dir data/artifacts \
  --tokenizer /path/to/embedding_model \
  --embed_model /path/to/embedding_model \
  --target_tokens 256 \
  --max_tokens 300 \
  --min_tokens 128 \
  --overlap_tokens 20
```

### 3. 启动VLLM服务（可选）

```bash
# 启动VLLM服务
python -m vllm.entrypoints.openai.api_server \
  --model /path/to/qwen2.5-7b-instruct \
  --port 8001 \
  --trust-remote-code \
  --tensor-parallel-size 1 \
  --served-model-name qwen2.5-7b-instruct \
  --gpu-memory-utilization 0.8
```

### 4. 运行问答系统

#### 使用 LlamaIndex (Jupyter Notebook)
```python
# 打开 rag.ipynb 并运行所有单元格
# 系统会自动加载索引并进行问答
```

#### 使用 LangChain (Python脚本)
```python
# 参考提供的LangChain代码示例
# 使用 ChatOpenAI 调用 VLLM 服务
```

## 🔧 配置说明

### 模型路径配置
- **嵌入模型**: `/root/autodl-tmp/embedding_models/BAAI/bge-base-zh-v1.5`
- **LLM模型**: `/root/autodl-tmp/models/Qwen/qwen/Qwen2.5-7B-Instruct`
- **VLLM服务**: `http://localhost:8001/v1`

### 参数调优
- **chunk_size**: 文档分块大小 (默认: 256 tokens)
- **overlap**: 分块重叠大小 (默认: 20 tokens)
- **similarity_top_k**: 检索文档数量 (默认: 3)
- **max_tokens**: 生成答案最大长度 (默认: 1024)

## 📊 性能指标

- **文档数量**: 2032个医学知识文档
- **索引大小**: ~500MB
- **检索速度**: <100ms
- **问答速度**: 2-5秒/问题（取决于模型配置）

## 🎯 使用场景

- **医学知识问答**: 基于医学术语库的智能问答
- **疾病诊断辅助**: 提供疾病相关信息的检索
- **医学教育**: 医学知识的快速检索和学习
- **临床决策支持**: 为医疗决策提供知识支持

## 🔍 功能特性

### 数据预处理
- 智能文档分块
- 语义相似度合并
- 多级节点合并
- 质量评估报告

### 检索增强
- 语义向量检索
- 多模态检索支持
- 检索结果重排序
- 上下文相关性评估

### 问答生成
- 多模型支持
- 批量问答处理
- 答案质量评估
- 结果持久化存储

## 🚨 注意事项

1. **模型路径**: 请根据您的实际环境修改模型路径
2. **内存要求**: 7B模型需要至少16GB显存
3. **数据隐私**: 医学数据涉及隐私，请妥善处理
4. **模型许可**: 请遵守相关模型的使用许可协议

## 🤝 贡献指南

欢迎提交Issue和Pull Request来改进项目！

1. Fork 项目
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 打开 Pull Request

## 📄 许可证

本项目采用 MIT 许可证 - 查看 [LICENSE](LICENSE) 文件了解详情

## 📞 联系方式

- 项目维护者: [Your Name]
- 邮箱: [your.email@example.com]
- 项目链接: [https://github.com/your-username/zy_rag](https://github.com/your-username/zy_rag)

## 🙏 致谢

- [LlamaIndex](https://github.com/run-llama/llama_index) - RAG框架
- [LangChain](https://github.com/langchain-ai/langchain) - LLM应用框架
- [BGE Embeddings](https://github.com/BAAI/bge-embedding) - 中文嵌入模型
- [Qwen](https://github.com/QwenLM/Qwen) - 大语言模型

---

⭐ 如果这个项目对您有帮助，请给它一个星标！
