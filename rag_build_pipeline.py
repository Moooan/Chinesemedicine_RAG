# rag_build_pipeline.py
# 功能：从 chunks.jsonl 出发 -> 合并短节点 -> 按 token=256 切块 -> 生成向量 -> 建 FAISS 索引
# 依赖：
#   基础：pip install torch transformers faiss-cpu
#   若用 sbert 后端：pip install sentence-transformers
# 用法示例见文件末尾 __main__ 中注释。


import json, re, argparse
from pathlib import Path
from typing import List, Dict, Any
import numpy as np
import faiss
import torch
from tqdm import tqdm

# =========================
# 参数
# =========================
def parse_args():
    p = argparse.ArgumentParser("RAG build pipeline: merge -> split(256 toks) -> embed -> FAISS")
    p.add_argument("--data", type=str, required=True, help="输入 chunks.jsonl")
    p.add_argument("--out_dir", type=str, default="artifacts", help="输出目录（含所有中间产物）")

    # tokenizer（用于计数与切分）
    p.add_argument("--tokenizer", type=str, required=True, help="BGE tokenizer 的本地路径或模型名（仅用于计数）")

    # 切分参数（对齐 LlamaIndex SentenceSplitter(chunk_size=256)）
    p.add_argument("--target_tokens", type=int, default=256)
    p.add_argument("--max_tokens", type=int, default=300)
    p.add_argument("--min_tokens", type=int, default=128)
    p.add_argument("--overlap_tokens", type=int, default=20)

    # 合并参数（同父级短节点向后合并，直到不少于该 token 数）
    p.add_argument("--merge_min_tokens", type=int, default=220)

    # 向量模型与后端
    p.add_argument("--embed_model", type=str, required=True,
                   help="向量模型（本地路径或HF名），例如 /root/autodl-tmp/embedding_models/BAAI/bge-base-zh-v1.5")
    p.add_argument("--backend", type=str, choices=["sbert", "hf"], default="sbert", help="sbert=sentence-transformers; hf=transformers")
    p.add_argument("--pooling", type=str, choices=["cls", "mean"], default="cls", help="[hf后端] 池化策略")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--save_texts", action="store_true", help="保存嵌入前的文本数组 texts.npy")
    p.add_argument("--debug", action="store_true",default = True, help="输出详细调试日志")

    return p.parse_args()
    
# =========================
# 工具函数：读取/清洗（修复语法错误）
# =========================
def build_full_text(row: Dict[str, Any]) -> str:
    """将所有字段整合为完整文本，保留原始信息"""
    parts = []
    
    # 添加路径信息
    if row.get("short_path"):
        parts.append(f"路径：{row['short_path']}")
    
    # 添加章节号和标题
    num = (row.get("num") or "").strip()
    title = (row.get("title") or "").strip()
    if num or title:
        header_parts = []
        if num:
            header_parts.append(num)
        if title:
            header_parts.append(title)
        parts.append(" ".join(header_parts))
    
    # 添加别名
    aliases = [a.strip() for a in (row.get("aliases") or []) if a and a.strip()]
    if aliases:
        parts.append(f"（别名：{'；'.join(aliases)}）")
    
    # 添加内容（处理列表或字符串格式）
    content = row.get("content") or ""
    if isinstance(content, list):
        content = "\n".join([c for c in content if c and c.strip()])
    if content.strip():
        parts.append(content.strip())
    
    # 用换行连接所有部分
    return "\n".join(parts)

def row_text(row: Dict[str, Any]) -> str:
    """优先用 row['content']；否则使用完整整合的文本（修复嵌套列表问题）"""
    if row.get("content"):
        # 处理content为列表或字符串的情况
        content = row["content"]
        
        # 递归扁平化嵌套列表
        def flatten(content):
            if isinstance(content, list):
                result = []
                for item in content:
                    # 如果元素还是列表，继续扁平化
                    if isinstance(item, list):
                        result.extend(flatten(item))
                    else:
                        result.append(str(item).strip())  # 确保转为字符串后再strip
                return result
            else:
                return [str(content).strip()]  # 非列表直接转为字符串
        
        # 扁平化处理并过滤空值
        flat_content = flatten(content)
        non_empty = [c for c in flat_content if c]
        
        if non_empty:
            return "\n".join(non_empty)
    
    # 若content为空或处理后无内容，用整合文本
    return build_full_text(row)

# =========================
# 句子切分 & token 计数
# =========================
SPLIT_RE = re.compile(r"(?<=[。！？!?；;：:])")

def sentence_split(text: str) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []
    out = []
    for para in re.split(r"\n+", text):
        para = para.strip()
        if not para:
            continue
        parts = [p.strip() for p in SPLIT_RE.split(para) if p.strip()]
        out.extend(parts)
    return out

def get_tokenizer(tok_id_or_path: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(tok_id_or_path)

def count_tokens(tok, text: str) -> int:
    return len(tok.encode(text, add_special_tokens=False))
# =========================
# 工具函数：新增单个节点的完整文本生成
# =========================
def format_node_text(node: Dict[str, Any]) -> str:
    """将单个节点的num、title、short_path、content格式化为完整文本块"""
    parts = []
    # 节点头部（包含num、title、short_path）
    header = []
    if node.get("num"):
        header.append(node["num"])
    if node.get("title"):
        header.append(node["title"])
    if header:
        parts.append(" ".join(header))
    
    # 路径信息
    if node.get("short_path"):
        parts.append(f"{node['short_path']}")
    
    # 内容处理 - 兼容两种数据格式
    # 1. 原始格式：{"id": "...", "text": "...", "meta": {...}}
    # 2. 合并后格式：{"content": [...], ...}
    if "text" in node and node["text"]:
        # 原始格式：直接使用text字段
        parts.append(node["text"])
    else:
        # 合并后格式：处理content字段
        content = node.get("content") or []
        def flatten_content(c):
            if isinstance(c, list):
                return [str(item).strip() for sublist in c for item in flatten_content(sublist)]
            else:
                return [str(c).strip()]
        flat_content = [c for c in flatten_content(content) if c]
        if flat_content:
            parts.append("\n".join(flat_content))
    
    return "\n\n".join(parts)


# =========================
# 阶段 1：同父级短节点合并（修改合并逻辑）
# =========================
def merge_short_by_parent(rows: List[Dict[str, Any]], tok, min_tokens: int) -> List[Dict[str, Any]]:
    def ntoks(s): return count_tokens(tok, s)
    
    # 预处理：建立子节点索引
    child_index = {}
    for idx, row in enumerate(rows):
        parent_num = row.get("parent_num")
        if parent_num:
            if parent_num not in child_index:
                child_index[parent_num] = []
            child_index[parent_num].append((idx, row))

    out = []
    i = 0
    processed_indices = set()
    
    while i < len(rows):
        if i in processed_indices:
            i += 1
            continue
            
        cur = rows[i]
        cur_num = cur.get("num") or ""
        parent = cur.get("parent_num")
        
        # 跳过根节点
        if not cur_num and parent is None and cur.get("level") == 0:
            i += 1
            continue
            
        # 格式化当前节点为文本块
        cur_block = format_node_text(cur)
        cur_tok = ntoks(cur_block)
        
        # 收集合并的节点信息
        merged_blocks = [cur_block]  # 存储每个节点的完整文本块
        merged_nodes = [cur]  # 存储原始节点信息（用于后续content保留）
        merged_ids = [cur_num or f"idx{i}"]
        merged_indices = {i}
        
        # 合并字段初始化（保留主节点的元信息）
        merged_fields = {
            "num": cur_num,
            "title": cur.get("title"),
            "short_path": cur.get("short_path"),
            "aliases": cur.get("aliases"),
            "parent_num": parent,
            "level": cur.get("level"),
            "content": [cur.get("content")] if cur.get("content") else []  # 保留原始content结构
        }
        
        # 第一步：合并子节点（标记合并类型）
        has_children = cur_num in child_index
        merge_type = None
        if has_children and cur_tok < min_tokens:
            children = sorted(child_index[cur_num], key=lambda x: x[0])
            for child_idx, child_row in children:
                if child_idx in processed_indices:
                    continue
                child_block = format_node_text(child_row)
                child_tok = ntoks(child_block)
                new_total_tok = ntoks("\n\n---\n\n".join(merged_blocks + [child_block]))
                
                if new_total_tok <= min_tokens * 1.5:
                    merged_blocks.append(child_block)
                    merged_nodes.append(child_row)
                    merged_ids.append(child_row.get("num") or f"idx{child_idx}")
                    merged_indices.add(child_idx)
                    merged_fields["content"].append(child_row.get("content"))
                    merge_type = "parent-child"  # 标记为父子合并
                    
                    # 补充主节点字段（取第一个非空值）
                    if not merged_fields["short_path"]:
                        merged_fields["short_path"] = child_row.get("short_path")
                    if not merged_fields["title"]:
                        merged_fields["title"] = child_row.get("title")
                
                if ntoks("\n\n---\n\n".join(merged_blocks)) >= min_tokens:
                    break
        
        # 第二步：合并兄弟节点（标记合并类型）
        if ntoks("\n\n---\n\n".join(merged_blocks)) < min_tokens:
            j = i + 1
            while j < len(rows) and j not in processed_indices:
                next_row = rows[j]
                if next_row.get("parent_num") == parent:
                    next_block = format_node_text(next_row)
                    next_tok = ntoks(next_block)
                    new_total_tok = ntoks("\n\n---\n\n".join(merged_blocks + [next_block]))
                    
                    if new_total_tok <= min_tokens * 1.5:
                        merged_blocks.append(next_block)
                        merged_nodes.append(next_row)
                        merged_ids.append(next_row.get("num") or f"idx{j}")
                        merged_indices.add(j)
                        merged_fields["content"].append(next_row.get("content"))
                        merge_type = "sibling"  # 标记为兄弟合并
                        
                        if not merged_fields["short_path"]:
                            merged_fields["short_path"] = next_row.get("short_path")
                        if not merged_fields["title"]:
                            merged_fields["title"] = next_row.get("title")
                        
                        j += 1
                        if ntoks("\n\n---\n\n".join(merged_blocks)) >= min_tokens:
                            break
                    else:
                        break
                else:
                    break
        
        # 合并文本（用分隔符拼接所有节点块）
        merged_text = "\n\n---\n\n".join(merged_blocks)
        
        # 添加合并结果
        out.append({
            **merged_fields,
            "text": merged_text,
            "meta": {
                "merged_from": merged_ids,
                "merged_type": merge_type or "single",  # 记录合并类型
                "merged_children": has_children
            }
        })
        
        processed_indices.update(merged_indices)
        i += 1
    
    return out


# =========================
# 阶段 2：按 token 切块（适配新的文本格式）
# =========================
def split_to_target_tokens(merged_rows: List[Dict[str, Any]], tok, target: int, max_tok: int, min_tok: int, overlap: int):
    out_items = []
    txt_lines = []

    for row in merged_rows:
        # 直接使用合并后的完整文本（已包含所有节点的结构）
        base_text = row["text"]
        # 提取主节点头部信息（用于chunk前缀）
        header_parts = []
        if row.get("num"):
            header_parts.append(row["num"])
        if row.get("title"):
            header_parts.append(row["title"])
        header_text = " ".join(header_parts) if header_parts else ""

        sents = sentence_split(base_text)
        if not sents:
            if header_text and count_tokens(tok, header_text) > 0:
                out_items.append({
                    "id": f"{row.get('num') or row.get('title') or 'X'}-e1",**{k: row.get(k) for k in ["num", "title", "short_path", "aliases", "parent_num", "level", "content"]},
                    "text": header_text,
                    "meta": {**row.get("meta", {}), "sec_num": row.get("num"), "title": row.get("title")}
                })
                txt_lines.append(header_text + "\n")
            continue

        i = 0
        chunk_idx = 1
        while i < len(sents):
            cur_sents, cur_tokens = [], count_tokens(tok, header_text)
            # 构建当前chunk
            while i < len(sents):
                s = sents[i]
                s_tok = count_tokens(tok, s)
                if not cur_sents and (cur_tokens + s_tok) > max_tok:
                    cur_sents.append(s); cur_tokens += s_tok; i += 1; break
                if (cur_tokens + s_tok) <= max_tok:
                    cur_sents.append(s); cur_tokens += s_tok; i += 1
                    if cur_tokens >= target:
                        break
                else:
                    break
            # 补充短句
            while cur_tokens < min_tok and i < len(sents):
                s = sents[i]
                s_tok = count_tokens(tok, s)
                if (cur_tokens + s_tok) <= max_tok:
                    cur_sents.append(s); cur_tokens += s_tok; i += 1
                else:
                    break

            body_text = "\n".join(cur_sents).strip()
            full_text = f"{header_text}\n{body_text}".strip() if header_text else body_text
            tok_cnt = count_tokens(tok, full_text)
            if tok_cnt == 0:
                continue

            out_items.append({
                "id": f"{(row.get('num') or row.get('title') or 'X')}-{chunk_idx}",**{k: row.get(k) for k in ["num", "title", "short_path", "aliases", "parent_num", "level", "content"]},
                "text": full_text,
                "meta": {**row.get("meta", {}), "sec_num": row.get("num"), "title": row.get("title")}
            })
            txt_lines.append(full_text + "\n")
            chunk_idx += 1

            # 处理重叠
            if overlap > 0 and i < len(sents):
                back, acc = 0, 0
                while (len(cur_sents) - 1 - back) >= 0 and acc < overlap:
                    acc += count_tokens(tok, cur_sents[-1 - back]); back += 1
                i = max(0, i - back)

    return out_items, txt_lines
    
# =========================
# 阶段 3：生成向量并建 FAISS
# =========================
def embed_sbert(texts: List[str], model_name: str, device: str, batch_size: int) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name, device=device)
    instr = "为这个句子生成表示以用于检索相关文章："
    corpus = [instr + t for t in texts]
    embs = model.encode(corpus, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True)
    return embs.astype(np.float32)

def mean_pooling(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts

@torch.no_grad()
def embed_hf(texts: List[str], model_name: str, device: str, batch_size: int, pooling: str) -> np.ndarray:
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModel.from_pretrained(model_name).to(device).eval()
    instr = "为这个句子生成表示以用于检索相关文章："
    corpus = [instr + t for t in texts]
    vecs = []
    for i in range(0, len(corpus), batch_size):
        batch = corpus[i:i+batch_size]
        enc = tok(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
        out = mdl(** enc)
        if pooling == "mean":
            emb = mean_pooling(out.last_hidden_state, enc["attention_mask"])
        else:
            emb = out.last_hidden_state[:, 0]
        emb = torch.nn.functional.normalize(emb, p=2, dim=1)
        vecs.append(emb.detach().cpu().numpy())
    return np.vstack(vecs).astype(np.float32)

def build_faiss(embs: np.ndarray, id_map: List[Dict[str, Any]], out_dir: Path):
    dim = embs.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embs)
    faiss.write_index(index, str(out_dir / "faiss.index"))
    # 保存id_map时确保格式正确
    (out_dir / "id_map.json").write_text(json.dumps(id_map, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✅ FAISS -> {out_dir/'faiss.index'}")
    print(f"✅ id_map -> {out_dir/'id_map.json'}（已包含content字段）")

def save_llamaindex_documents(split_items: List[Dict[str, Any]], out_dir: Path):
    """保存为LlamaIndex可以直接导入的document node格式"""
    documents = []
    
    for item in split_items:
        # 构建LlamaIndex Document对象
        # 兼容两种数据格式：原始格式和合并后的格式
        if "id" in item and "meta" in item:
            # 原始格式：{"id": "...", "num": "...", "title": "...", "text": "...", "meta": {...}}
            doc = {
                "text": item.get("text", ""),
                "doc_id": item.get("id", ""),
                "metadata": {
                    "num": item.get("num", ""),
                    "title": item.get("title", ""),
                    "short_path": item.get("short_path", ""),
                    "aliases": item.get("aliases", []),
                    "parent_num": item.get("parent_num", ""),
                    "level": item.get("level", 0),
                    "content": item.get("content", []),
                    # 保留原有的meta信息
                    **item.get("meta", {})
                }
            }
        else:
            # 合并后的格式：{"num": "...", "title": "...", "text": "...", "metadata": {...}}
            doc = {
                "text": item.get("text", ""),
                "doc_id": item.get("id", ""),
                "metadata": {
                    "num": item.get("num", ""),
                    "title": item.get("title", ""),
                    "short_path": item.get("short_path", ""),
                    "aliases": item.get("aliases", []),
                    "parent_num": item.get("parent_num", ""),
                    "level": item.get("level", 0),
                    "content": item.get("content", []),
                    # 保留原有的meta信息
                    **item.get("meta", {})
                }
            }
        documents.append(doc)
    
    # 保存为JSON格式（LlamaIndex可以直接加载）
    llamaindex_json_path = out_dir / "documents_llamaindex.json"
    with llamaindex_json_path.open("w", encoding="utf-8") as f:
        json.dump(documents, f, ensure_ascii=False, indent=2)
    
    # 保存为JSONL格式（每行一个document）
    llamaindex_jsonl_path = out_dir / "documents_llamaindex.jsonl"
    with llamaindex_jsonl_path.open("w", encoding="utf-8") as f:
        for doc in documents:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    
    print(f"✅ LlamaIndex documents -> {llamaindex_json_path} (JSON格式)")
    print(f"✅ LlamaIndex documents -> {llamaindex_jsonl_path} (JSONL格式)")
    print(f"📊 共保存 {len(documents)} 个document nodes")

# =========================
# 新增功能：检查 chunk 合理性
# =========================
def check_chunks_quality(split_items, tok, output_path, args):
    """分析chunk的token分布、识别异常片段，并生成检查报告"""
    chunk_stats = []
    for item in split_items:
        text = item.get("text", "")
        tok_count = count_tokens(tok, text)
        chunk_stats.append({
            "id": item["id"],
            "num": item.get("num", "N/A"),
            "title": item.get("title", "N/A"),
            "token_count": tok_count,
            "text": text[:100] + "..." if len(text) > 100 else text  # 预览文本
        })

    all_toks = [s["token_count"] for s in chunk_stats]
    mean_tok = int(np.mean(all_toks)) if all_toks else 0
    min_tok = min(all_toks) if all_toks else 0
    max_tok = max(all_toks) if all_toks else 0
    median_tok = int(np.median(all_toks)) if all_toks else 0

    short_threshold = args.min_tokens * 0.5
    short_chunks = [s for s in chunk_stats if s["token_count"] < short_threshold]
    long_chunks = [s for s in chunk_stats if s["token_count"] > args.max_tokens]

    report = []
    report.append("="*50)
    report.append("Chunk质量检查报告")
    report.append("="*50)
    report.append(f"总片段数：{len(split_items)}")
    report.append(f"Token分布：均值={mean_tok}，中位数={median_tok}，最小={min_tok}，最大={max_tok}")
    report.append(f"过短片段（<{short_threshold} token）：{len(short_chunks)}个")
    report.append(f"过长片段（>{args.max_tokens} token）：{len(long_chunks)}个\n")

    if short_chunks:
        report.append("-"*30)
        report.append("过短片段示例（前5个）：")
        for s in short_chunks[:5]:
            report.append(f"ID: {s['id']} | 章节: {s['num']} | Token数: {s['token_count']}")
            report.append(f"文本预览: {s['text']}\n")

    if long_chunks:
        report.append("-"*30)
        report.append("过长片段示例（前5个）：")
        for s in long_chunks[:5]:
            report.append(f"ID: {s['id']} | 章节: {s['num']} | Token数: {s['token_count']}")
            report.append(f"文本预览: {s['text']}\n")

    report.append("="*50)
    report.append("检查建议：")
    if len(short_chunks) > len(split_items)*0.1:
        report.append(f"- 过短片段占比过高，建议降低merge_min_tokens（当前{args.merge_min_tokens}），减少碎片化")
    if long_chunks:
        report.append(f"- 存在过长片段，建议检查split_to_target_tokens函数的max_tokens限制逻辑")
    report.append("="*50)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report))
    print(f"📊 chunk质量报告已保存至：{output_path}")

# =========================
# 主流程
# =========================
def main():
    args = parse_args()
    in_path = Path(args.data)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    # 读原始 nodes
    rows = [json.loads(l) for l in in_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Loaded {len(rows)} nodes from {in_path}")

    # tokenizer
    tok = get_tokenizer(args.tokenizer)

    # 阶段1：合并短节点
    merged_rows = merge_short_by_parent(rows, tok, args.merge_min_tokens)
    merged_path = out_dir / "chunks.merged.jsonl"
    with merged_path.open("w", encoding="utf-8") as f:
        for r in merged_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"✅ merged -> {merged_path} (rows={len(merged_rows)})")

    # 阶段2：按 token 切块
    split_items, txt_preview = split_to_target_tokens(
        merged_rows, tok,
        target=args.target_tokens, max_tok=args.max_tokens,
        min_tok=args.min_tokens, overlap=args.overlap_tokens
    )
    split_jsonl = out_dir / "chunks.lindex.jsonl"
    split_txt   = out_dir / "chunks.lindex.txt"
    with split_jsonl.open("w", encoding="utf-8") as fj:
        for it in split_items:
            fj.write(json.dumps(it, ensure_ascii=False) + "\n")
    split_txt.write_text("\n".join(txt_preview), encoding="utf-8")
    print(f"✅ split -> {split_jsonl} (chunks={len(split_items)})")
    print(f"📝 preview -> {split_txt}")
    
    # 新增：保存LlamaIndex document node格式
    save_llamaindex_documents(split_items, out_dir)

    # 统计 token 分布
    toks = [count_tokens(tok, it["text"]) for it in split_items if it.get("text")]
    if toks:
        print(f"token stats: mean={int(np.mean(toks))}, min={min(toks)}, max={max(toks)}")

    # 检查chunk质量
    check_report_path = out_dir / "chunk_quality_report.txt"
    check_chunks_quality(split_items, tok, check_report_path, args)

    # 阶段3：嵌入 & 建 FAISS（精简id_map）
    texts = [it["text"] for it in split_items]
    # 只保留id、text、meta
    id_map = [{
        "id": it["id"],  # 保留id，用于唯一标识
        "text": it["text"],  # 合并后的完整文本
        "meta": it.get("meta", {})  # 包含合并来源、类型等元信息
    } for it in split_items
        if it.get("level") != 0]  # 过滤根节点

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Embedding backend={args.backend} | model={args.embed_model} | device={device}")

    if args.backend == "sbert":
        embs = embed_sbert(texts, args.embed_model, device, args.batch_size)
    else:
        embs = embed_hf(texts, args.embed_model, device, args.batch_size, args.pooling)

    if args.save_texts:
        np.save(out_dir / "texts.npy", np.array(texts, dtype=object))
        print(f"🧾 saved texts -> {out_dir/'texts.npy'}")

    build_faiss(embs, id_map, out_dir)
    print("🎉 Done.")

if __name__ == "__main__":
    main()


"""
# 用法示例
# 1) sbert 后端（推荐，自动池化与归一化）
python rag_build_pipeline.py \
  --data data/processed/chunks.jsonl \
  --out_dir data/artifacts \
  --tokenizer /root/autodl-tmp/embedding_models/BAAI/bge-base-zh-v1.5 \
  --embed_model /root/autodl-tmp/embedding_models/BAAI/bge-base-zh-v1.5 \
  --backend sbert \
  --target_tokens 256 --max_tokens 300 --min_tokens 64 --overlap_tokens 20 \
  --merge_min_tokens 160 --batch_size 64 --save_texts

# 2) transformers 原生（可选 --pooling mean）
python rag_build_pipeline.py \
  --data data/processed/chunks.jsonl \
  --out_dir data/artifacts \
  --tokenizer /root/autodl-tmp/embedding_models/BAAI/bge-base-zh-v1.5 \
  --embed_model /root/autodl-tmp/embedding_models/BAAI/bge-base-zh-v1.5 \
  --backend hf --pooling cls \
  --target_tokens 256 --max_tokens 300 --min_tokens 128 --overlap_tokens 20 \
  --merge_min_tokens 128 --batch_size 64
  
"""