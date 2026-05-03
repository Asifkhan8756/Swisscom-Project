"""
graph_builder.py
Builds a NetworkX knowledge graph from Swisscom FAQ + company info JSON,
using sentence-transformers/all-MiniLM-L6-v2 for fast semantic embeddings.
"""
# =========================================
# 1. IMPORTS
# =========================================
import json
import pickle
import os
import argparse
import numpy as np
import networkx as nx
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity
from pyvis.network import Network

# =========================================
# 2. CONFIG
# =========================================
EMBEDDING_MODEL      = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_FAQ_PATH     = "data/qna_data.json"
DEFAULT_INFO_PATH    = "data/com_data.json"
SIMILARITY_THRESHOLD = 0.75
OUTPUT_GRAPH_HTML    = "graph.html"
EMBEDDING_CACHE_FILE = "embeddings_cache.pkl"
BATCH_SIZE           = 64  # MiniLM is light — bigger batches are fine

# =========================================
# 3. DATA LOADING
# =========================================
def load_data(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def load_all_data(faq_path: str, info_path: str) -> list[dict]:
    faq_data  = load_data(faq_path)
    info_data = load_data(info_path)
    print(f"Loaded {len(faq_data)} FAQ records from {faq_path}")
    print(f"Loaded {len(info_data)} company info records from {info_path}")
    return faq_data + info_data

def get_node_text(item: dict) -> str:
    if "question" in item and "answer" in item:
        return f"{item['question']} {item['answer']}"
    elif "title" in item and "content" in item:
        return f"{item['title']} {item['content']}"
    return " ".join(str(v) for v in item.values() if isinstance(v, str))

# =========================================
# 4. EMBEDDING  (masked mean-pool)
# =========================================
def _masked_mean_pool(
    token_embeddings: torch.Tensor,
    attention_mask: torch.Tensor,
) -> np.ndarray:
    """
    Weighted mean over real tokens only — padding tokens are excluded.
    Works identically for both batch and single-text calls.
    """
    mask_expanded = (
        attention_mask.unsqueeze(-1)
        .expand(token_embeddings.size())
        .float()
    )
    summed = torch.sum(token_embeddings * mask_expanded, dim=1)
    counts = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
    return (summed / counts).cpu().numpy()

def create_embeddings(
    texts: list[str],
    model_name: str = EMBEDDING_MODEL,
) -> np.ndarray:
    """
    Batch-embed a list of strings with masked mean-pool.
    Loads the model fresh — use get_or_create_embeddings() to avoid
    reloading on every call in long-running scripts.
    """
    print(f"Loading embedding model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model     = AutoModel.from_pretrained(model_name)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"  Running on: {device}")
    all_embeddings = []
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), BATCH_SIZE), desc="Embedding batches"):
            batch  = texts[i : i + BATCH_SIZE]
            inputs = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(device)
            outputs   = model(**inputs)
            batch_emb = _masked_mean_pool(
                outputs.last_hidden_state,
                inputs["attention_mask"],
            )
            all_embeddings.append(batch_emb)
            processed = min(i + BATCH_SIZE, len(texts))
            if processed % 200 == 0 or processed == len(texts):
                print(f"  Processed {processed}/{len(texts)} texts")
    embeddings = np.vstack(all_embeddings)
    print(f"Embeddings shape: {embeddings.shape}")
    return embeddings

def get_or_create_embeddings(
    texts: list[str],
    cache_file: str = EMBEDDING_CACHE_FILE,
) -> np.ndarray:
    """Load from .pkl cache if present, otherwise compute and save."""
    if os.path.exists(cache_file):
        print(f"Loading cached embeddings from {cache_file}...")
        with open(cache_file, "rb") as f:
            embeddings = pickle.load(f)
        print(f"Loaded embeddings shape: {embeddings.shape}")
        return embeddings
    embeddings = create_embeddings(texts)
    print(f"Caching embeddings to {cache_file}...")
    with open(cache_file, "wb") as f:
        pickle.dump(embeddings, f)
    return embeddings

# =========================================
# 5. BUILD GRAPH
# =========================================
def build_graph(
    data: list[dict],
    similarity_threshold: float = SIMILARITY_THRESHOLD,
) -> tuple[nx.Graph, dict[str, np.ndarray]]:
    G        = nx.Graph()
    node_ids = []
    texts    = []
    for item in tqdm(data, desc="Adding nodes"):
        node_id   = item["id"]
        node_type = item.get("type", "qa")
        label     = item.get("question") or item.get("title") or node_id
        G.add_node(node_id, type=node_type, label=label)
        node_ids.append(node_id)
        texts.append(get_node_text(item))
        if "category" in item:
            cat = item["category"]
            if not G.has_node(cat):
                G.add_node(cat, type="category")
            G.add_edge(node_id, cat)
        for tag in item.get("tags", []):
            if not G.has_node(tag):
                G.add_node(tag, type="tag")
            G.add_edge(node_id, tag)
    emb_matrix = get_or_create_embeddings(texts)
    embeddings = {nid: emb for nid, emb in zip(node_ids, emb_matrix)}
    print("Computing pairwise similarity and adding edges...")
    ids        = list(embeddings.keys())
    sim_matrix = cosine_similarity(emb_matrix)
    edge_count = 0
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if sim_matrix[i, j] > similarity_threshold:
                G.add_edge(ids[i], ids[j], weight=float(sim_matrix[i, j]))
                edge_count += 1
    print(f"Added {edge_count} similarity edges (threshold={similarity_threshold})")
    return G, embeddings

# =========================================
# 6. GRAPH RAG QUERY
# =========================================
def graph_rag_query(
    query: str,
    G: nx.Graph,
    embeddings: dict[str, np.ndarray],
    top_k: int = 3,
) -> tuple[list[str], list[str]]:
    """
    Embed the query with the same masked mean-pool method,
    rank all nodes by cosine similarity, expand via graph neighbours.
    """
    query_emb  = create_embeddings([query])[0]
    ids        = list(embeddings.keys())
    emb_matrix = np.vstack(list(embeddings.values()))
    sims   = cosine_similarity([query_emb], emb_matrix)[0]
    ranked = sorted(zip(ids, sims), key=lambda x: x[1], reverse=True)
    top_nodes = [n for n, _ in ranked[:top_k]]
    expanded  = set(top_nodes)
    for n in top_nodes:
        expanded.update(G.neighbors(n))
    return list(expanded), top_nodes

# =========================================
# 7. VISUALIZE (PYVIS)
# =========================================
COLOR_MAP = {
    "qa": "#00ffcc",
    "company_info": "#66aaff",
    "usage_page": "#aa66ff",
    "instructional_guide": "#ff9933",
    "data_offering": "#ff66aa",
    "category": "#ffcc00",
    "tag": "#ff6666",
}

def visualize_interactive(
    G: nx.Graph,
    highlight_nodes: list[str] | None = None,
    output_file: str = OUTPUT_GRAPH_HTML,
) -> None:
    net = Network(height="800px", width="100%", bgcolor="#111111", font_color="white")
    for node, data in G.nodes(data=True):
        node_type = data.get("type", "qa")
        color     = COLOR_MAP.get(node_type, "#aaaaaa")
        if highlight_nodes and node in highlight_nodes:
            color = "#00ff00"
        net.add_node(
            node,
            label=str(data.get("label", node))[:50],
            color=color,
            title=str(node),
        )
    for u, v, edge_data in G.edges(data=True):
        net.add_edge(u, v, value=edge_data.get("weight", 1.0))
    net.show(output_file, notebook=False)
    print(f"Interactive graph saved to: {output_file}")

# =========================================
# 8. MAIN
# =========================================
def main():
    parser = argparse.ArgumentParser(description="Build Swisscom knowledge graph")
    parser.add_argument("--faq", default=DEFAULT_FAQ_PATH)
    parser.add_argument("--info", default=DEFAULT_INFO_PATH)
    parser.add_argument("--threshold", type=float, default=SIMILARITY_THRESHOLD)
    parser.add_argument("--query", default="Roaming not working abroad")
    parser.add_argument("--output", default=OUTPUT_GRAPH_HTML)
    parser.add_argument(
        "--clear-cache",
        action="store_true",
        help="Delete cached embeddings and recompute from scratch",
    )
    args = parser.parse_args()
    if args.clear_cache and os.path.exists(EMBEDDING_CACHE_FILE):
        os.remove(EMBEDDING_CACHE_FILE)
        print("Embedding cache cleared.")
    data          = load_all_data(args.faq, args.info)
    G, embeddings = build_graph(data, similarity_threshold=args.threshold)
    print(f"\nGraph: {len(G.nodes)} nodes, {len(G.edges)} edges")
    expanded, top_nodes = graph_rag_query(args.query, G, embeddings)
    print(f"\nQuery: {args.query}")
    print("Top nodes:")
    for n in top_nodes:
        print(f"  {n}  ({G.nodes[n].get('label', '')[:60]})")
    print(f"Expanded context: {len(expanded)} nodes total")
    visualize_interactive(G, highlight_nodes=top_nodes, output_file=args.output)

if __name__ == "__main__":
    main()