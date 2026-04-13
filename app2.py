"""
app.py
Streamlit UI for the Swisscom Graph RAG Assistant.
Left column : chat interface.
Right column: interactive knowledge graph with query highlights.
"""
# =========================================
# 1. IMPORTS
# =========================================
import json
import os
import pickle
import numpy as np
import networkx as nx
import streamlit as st
import streamlit.components.v1 as components
import torch
from pyvis.network import Network
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer, AutoModel

# =========================================
# 2. CONFIG
# =========================================
EMBEDDING_MODEL      = "sentence-transformers/all-MiniLM-L6-v2"
SIMILARITY_THRESHOLD = 0.75
FAQ_PATH             = "data/qna_data.json"
INFO_PATH            = "data/com_data.json"
TOP_K                = 3
BATCH_SIZE           = 64
EMBEDDING_CACHE_FILE = "embeddings_cache.pkl"

# =========================================
# 3. HELPERS
# =========================================
def get_node_text(item: dict) -> str:
    if "question" in item and "answer" in item:
        return f"{item['question']} {item['answer']}"
    elif "title" in item and "content" in item:
        return f"{item['title']} {item['content']}"
    return " ".join(str(v) for v in item.values() if isinstance(v, str))

def _masked_mean_pool(
    token_embeddings: torch.Tensor,
    attention_mask: torch.Tensor,
) -> np.ndarray:
    mask_expanded = (
        attention_mask.unsqueeze(-1)
        .expand(token_embeddings.size())
        .float()
    )
    summed = torch.sum(token_embeddings * mask_expanded, dim=1)
    counts = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
    return (summed / counts).cpu().numpy()

# =========================================
# 4. CACHED RESOURCES
# =========================================
@st.cache_resource(show_spinner="Loading embedding model...")
def load_model():
    """
    Loads once per Streamlit session and stays in memory.
    No trust_remote_code needed for MiniLM.
    """
    tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
    model     = AutoModel.from_pretrained(EMBEDDING_MODEL)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return tokenizer, model, device

@st.cache_data(show_spinner="Loading knowledge base...")
def load_data(faq_path: str, info_path: str) -> list[dict]:
    with open(faq_path, "r", encoding="utf-8") as f:
        faq_data = json.load(f)
    with open(info_path, "r", encoding="utf-8") as f:
        info_data = json.load(f)
    return faq_data + info_data

def _batch_embed(
    texts: list[str],
    tokenizer,
    model,
    device: str,
) -> np.ndarray:
    """Masked mean-pool over a list of texts. Used for both graph build and queries."""
    all_embeddings = []
    with torch.no_grad():
        for i in range(0, len(texts), BATCH_SIZE):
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
    return np.vstack(all_embeddings)

def _embed_single(text: str, tokenizer, model, device: str) -> np.ndarray:
    """Convenience wrapper for a single string."""
    return _batch_embed([text], tokenizer, model, device)[0]

def _get_or_create_embeddings(
    texts: list[str],
    tokenizer,
    model,
    device: str,
) -> np.ndarray:
    """Disk-cached embeddings — survives Streamlit reruns."""
    if os.path.exists(EMBEDDING_CACHE_FILE):
        with open(EMBEDDING_CACHE_FILE, "rb") as f:
            embeddings = pickle.load(f)
        return embeddings
    embeddings = _batch_embed(texts, tokenizer, model, device)
    with open(EMBEDDING_CACHE_FILE, "wb") as f:
        pickle.dump(embeddings, f)
    return embeddings

@st.cache_resource(show_spinner="Building knowledge graph...")
def build_graph(_tokenizer, _model, _device, faq_path: str, info_path: str):
    """
    _ prefix = Streamlit skips hashing these args.
    Cache key = faq_path + info_path strings only.
    """
    data       = load_data(faq_path, info_path)
    G          = nx.Graph()
    node_ids   = []
    texts      = []
    id_to_item = {}
    for item in data:
        node_id   = item["id"]
        node_type = item.get("type", "qa")
        label     = item.get("question") or item.get("title") or node_id
        G.add_node(node_id, type=node_type, label=label)
        node_ids.append(node_id)
        texts.append(get_node_text(item))
        id_to_item[node_id] = item
        if "category" in item:
            cat = item["category"]
            if not G.has_node(cat):
                G.add_node(cat, type="category")
            G.add_edge(node_id, cat)
        for tag in item.get("tags", []):
            if not G.has_node(tag):
                G.add_node(tag, type="tag")
            G.add_edge(node_id, tag)
    emb_matrix = _get_or_create_embeddings(texts, _tokenizer, _model, _device)
    embeddings = {nid: emb for nid, emb in zip(node_ids, emb_matrix)}
    sim_matrix = cosine_similarity(emb_matrix)
    for i in range(len(node_ids)):
        for j in range(i + 1, len(node_ids)):
            if sim_matrix[i, j] > SIMILARITY_THRESHOLD:
                G.add_edge(
                    node_ids[i], node_ids[j],
                    weight=float(sim_matrix[i, j]),
                )
    return G, embeddings, id_to_item

# =========================================
# 5. QUERY
# =========================================
def query_graph(
    query: str,
    tokenizer,
    model,
    device: str,
    G: nx.Graph,
    embeddings: dict,
    top_k: int = TOP_K,
) -> tuple[list[str], list[str]]:
    q_emb      = _embed_single(query, tokenizer, model, device)
    ids        = list(embeddings.keys())
    emb_matrix = np.vstack(list(embeddings.values()))
    sims   = cosine_similarity([q_emb], emb_matrix)[0]
    ranked = sorted(zip(ids, sims.tolist()), key=lambda x: x[1], reverse=True)
    top_nodes = [n for n, _ in ranked[:top_k]]
    expanded  = set(top_nodes)
    for n in top_nodes:
        expanded.update(G.neighbors(n))
    return list(expanded), top_nodes

# =========================================
# 6. GRAPH VISUALIZATION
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

def render_graph(G: nx.Graph, highlight_nodes: list[str] | None = None) -> None:
    net = Network(height="600px", width="100%", bgcolor="#111", font_color="white")
    for node, data in G.nodes(data=True):
        node_type = data.get("type", "qa")
        color     = COLOR_MAP.get(node_type, "#aaaaaa")
        if highlight_nodes and node in highlight_nodes:
            color = "#00ff00"
        net.add_node(
            node,
            label=str(data.get("label", node))[:40],
            color=color,
            title=str(node),
        )
    for u, v, edge_data in G.edges(data=True):
        net.add_edge(u, v, value=edge_data.get("weight", 1.0))
    html = net.generate_html()
    components.html(html, height=640, scrolling=False)

# =========================================
# 7. STREAMLIT APP
# =========================================
st.set_page_config(page_title="Swisscom Graph RAG", layout="wide")
st.title("📡 Swisscom Graph RAG Assistant")

tokenizer, model, device = load_model()
G, embeddings, id_to_item = build_graph(
    tokenizer, model, device, FAQ_PATH, INFO_PATH
)

col_chat, col_graph = st.columns([1, 2])

# =========================================
# 8. CHAT COLUMN
# =========================================
with col_chat:
    st.subheader("💬 Ask a question")
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "top_nodes" not in st.session_state:
        st.session_state.top_nodes = []
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    user_query = st.chat_input("e.g. How do I activate roaming?")
    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)
        with st.spinner("Searching graph..."):
            expanded, top_nodes = query_graph(
                user_query, tokenizer, model, device, G, embeddings
            )
            st.session_state.top_nodes = top_nodes
        answer_parts = []
        for n in top_nodes:
            item = id_to_item.get(n)
            if item is None:
                continue
            if "answer" in item:
                answer_parts.append(f"**{item['question']}**\n\n{item['answer']}")
            elif "content" in item:
                answer_parts.append(f"**{item['title']}**\n\n{item['content']}")
        answer = (
            "\n\n---\n\n".join(answer_parts)
            if answer_parts
            else "No matching content found. Try rephrasing your question."
        )
        st.session_state.messages.append({"role": "assistant", "content": answer})
        with st.chat_message("assistant"):
            st.markdown(answer)
        with st.expander(f"🔍 Retrieved {len(expanded)} graph nodes"):
            for n in expanded:
                node_type = G.nodes[n].get("type", "?")
                label     = G.nodes[n].get("label", n)
                st.markdown(f"- `{node_type}` · {label[:80]}")

# =========================================
# 9. GRAPH COLUMN
# =========================================
with col_graph:
    st.subheader("🕸️ Knowledge Graph")
    st.caption(
        "🟢 Query match · 🩵 Q&A · 🔵 Company info · "
        "🟣 Usage page · 🟠 Guide · 🩷 Data offering · "
        "🟡 Category · 🔴 Tag"
    )
    render_graph(G, highlight_nodes=st.session_state.get("top_nodes"))