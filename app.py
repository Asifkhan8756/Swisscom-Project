"""
app.py
Streamlit UI for the Swisscom Graph RAG Assistant.
Sidebar navigation: Chatbot | Knowledge Graph
"""

# =========================================
# 1. IMPORTS
# =========================================
import json
import os
import pickle
import random
import numpy as np
import networkx as nx
import streamlit as st
import streamlit.components.v1 as components
import torch
from pyvis.network import Network
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM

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
LLM_MODEL            = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_NEW_TOKENS       = 128
LLM_TEMPERATURE      = 0.3

SYSTEM_PROMPT = (
    "You are a helpful customer support assistant for Swisscom, "
    "Switzerland's leading telecommunications company. "
    "You answer questions exclusively about Swisscom products, services, plans, "
    "troubleshooting, network, roaming, billing, and company information. "
    "You are given relevant context retrieved from the Swisscom knowledge base. "
    "Use it to give accurate, concise answers. "
    "If the context does not contain enough information to answer the question, "
    "say so honestly — do not invent details. "
    "Always be polite, clear, and professional. "
    "Reply in the same language the user writes in."
)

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
def load_embed_model():
    tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
    model     = AutoModel.from_pretrained(EMBEDDING_MODEL)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return tokenizer, model, device

@st.cache_resource(show_spinner="Loading Qwen2.5-1.5B-Instruct...")
def load_llm():
    """
    SmolLM2-1.7B-Instruct — ~3.4 GB RAM on CPU, fast enough for a demo.
    Straightforward transformers load, no custom architecture issues.
    """
    device    = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
    model     = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    return tokenizer, model

@st.cache_data(show_spinner="Loading knowledge base...")
def load_data(faq_path: str, info_path: str) -> list[dict]:
    with open(faq_path, "r", encoding="utf-8") as f:
        faq_data = json.load(f)
    with open(info_path, "r", encoding="utf-8") as f:
        info_data = json.load(f)
    return faq_data + info_data

def _batch_embed(texts: list[str], tokenizer, model, device: str) -> np.ndarray:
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
    return _batch_embed([text], tokenizer, model, device)[0]

def _get_or_create_embeddings(
    texts: list[str], tokenizer, model, device: str
) -> np.ndarray:
    if os.path.exists(EMBEDDING_CACHE_FILE):
        with open(EMBEDDING_CACHE_FILE, "rb") as f:
            return pickle.load(f)
    embeddings = _batch_embed(texts, tokenizer, model, device)
    with open(EMBEDDING_CACHE_FILE, "wb") as f:
        pickle.dump(embeddings, f)
    return embeddings

@st.cache_resource(show_spinner="Building knowledge graph...")
def build_graph(_tokenizer, _model, _device, faq_path: str, info_path: str):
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
            G.add_edge(node_id, cat, relation="belongs_to")
        for tag in item.get("tags", []):
            if not G.has_node(tag):
                G.add_node(tag, type="tag")
            G.add_edge(node_id, tag, relation="tagged_as")

    emb_matrix = _get_or_create_embeddings(texts, _tokenizer, _model, _device)
    embeddings = {nid: emb for nid, emb in zip(node_ids, emb_matrix)}

    sim_matrix = cosine_similarity(emb_matrix)
    rows, cols = np.where(np.triu(sim_matrix > SIMILARITY_THRESHOLD, k=1))
    for r, c in zip(rows, cols):
        G.add_edge(
            node_ids[r], node_ids[c],
            weight=float(sim_matrix[r, c]),
            relation="similar_to",
        )

    G.graph["emb_matrix"] = emb_matrix
    G.graph["node_ids"]   = node_ids

    return G, embeddings, id_to_item

# =========================================
# 5. LLM ANSWER GENERATION
# =========================================
def generate_answer(
    user_query: str,
    retrieved_items: list[dict],
    llm_tokenizer,
    llm_model,
) -> str:
    context_parts = []
    for item in retrieved_items:
        if "question" in item and "answer" in item:
            context_parts.append(f"Q: {item['question']}\nA: {item['answer']}")
        elif "title" in item and "content" in item:
            context_parts.append(f"{item['title']}:\n{item['content']}")
    context = "\n\n---\n\n".join(context_parts) if context_parts else "No specific context retrieved."

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Context from the Swisscom knowledge base:\n\n{context}"
                f"\n\nQuestion: {user_query}"
            ),
        },
    ]

    tokenized      = llm_tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    input_ids      = tokenized["input_ids"].to(llm_model.device)
    attention_mask = tokenized["attention_mask"].to(llm_model.device)

    with torch.no_grad():
        output_ids = llm_model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=LLM_TEMPERATURE,
            do_sample=True,
            pad_token_id=llm_tokenizer.eos_token_id,
            eos_token_id=llm_tokenizer.eos_token_id,
            repetition_penalty=1.1,
        )

    new_tokens = output_ids[0][input_ids.shape[-1]:]
    return llm_tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

# =========================================
# 6. GRAPH RAG QUERY
# =========================================
def query_graph(
    query: str,
    tokenizer,
    model,
    device: str,
    G: nx.Graph,
    top_k: int = TOP_K,
) -> tuple[list[str], list[str]]:
    q_emb      = _embed_single(query, tokenizer, model, device)
    emb_matrix = G.graph["emb_matrix"]
    node_ids   = G.graph["node_ids"]
    sims       = cosine_similarity([q_emb], emb_matrix)[0]
    top_idx    = np.argpartition(sims, -top_k)[-top_k:]
    top_idx    = top_idx[np.argsort(sims[top_idx])[::-1]]
    top_nodes  = [node_ids[i] for i in top_idx]
    expanded   = set(top_nodes)
    for n in top_nodes:
        expanded.update(G.neighbors(n))
    return list(expanded), top_nodes

# =========================================
# 7. GRAPH VISUALIZATION
# =========================================
COLOR_MAP = {
    "qa":                  "#00ffcc",
    "company_info":        "#66aaff",
    "usage_page":          "#aa66ff",
    "instructional_guide": "#ff9933",
    "data_offering":       "#ff66aa",
    "category":            "#ffcc00",
    "tag":                 "#ff6666",
}

def render_graph(
    G: nx.Graph,
    highlight_nodes: list[str] | None = None,
    filter_type: str | None = None,
    max_nodes: int = 200,
) -> None:
    net = Network(
        height="100%",
        width="100%",
        bgcolor="#0d1117",
        font_color="#c9d1d9",
        select_menu=False,
        filter_menu=False,
    )
    net.set_options("""
    {
      "physics": {
        "enabled": true,
        "solver": "forceAtlas2Based",
        "forceAtlas2Based": {
          "gravitationalConstant": -60,
          "centralGravity": 0.003,
          "springLength": 100,
          "springConstant": 0.08,
          "damping": 0.6
        },
        "stabilization": { "iterations": 150, "fit": true }
      },
      "edges": {
        "smooth": { "type": "continuous", "roundness": 0.2 },
        "color": { "inherit": false, "color": "#30363d", "highlight": "#58a6ff" },
        "width": 0.8
      },
      "nodes": {
        "borderWidth": 1.5,
        "shadow": { "enabled": true, "size": 8, "color": "rgba(0,0,0,0.5)" },
        "font": { "size": 11, "face": "monospace" }
      },
      "interaction": {
        "hover": true,
        "tooltipDelay": 100,
        "hideEdgesOnDrag": true
      }
    }
    """)

    visible_nodes = set()
    if highlight_nodes:
        for n in highlight_nodes:
            visible_nodes.add(n)
            visible_nodes.update(G.neighbors(n))

    all_nodes = list(G.nodes())
    if filter_type:
        all_nodes = [n for n in all_nodes if G.nodes[n].get("type") == filter_type]

    remaining = [n for n in all_nodes if n not in visible_nodes]
    random.seed(42)
    sample = random.sample(remaining, min(max_nodes - len(visible_nodes), len(remaining)))
    visible_nodes.update(sample)

    for node in visible_nodes:
        data      = G.nodes[node]
        node_type = data.get("type", "qa")
        color     = COLOR_MAP.get(node_type, "#aaaaaa")
        is_hl     = bool(highlight_nodes and node in highlight_nodes)
        size      = 20 if is_hl else (14 if node_type == "category" else 10)
        border    = "#ffffff" if is_hl else color
        if is_hl:
            color = "#00ff88"
        label = str(data.get("label", node))
        short = label[:35] + "…" if len(label) > 35 else label
        net.add_node(
            node,
            label=short,
            color={"background": color, "border": border},
            size=size,
            title=f"<b>{node_type}</b><br>{label}",
        )

    for u, v, edata in G.edges(data=True):
        if u in visible_nodes and v in visible_nodes:
            relation = edata.get("relation", "")
            net.add_edge(
                u, v,
                value=edata.get("weight", 0.5),
                title=relation,
                color={"color": "#58a6ff40" if relation == "similar_to" else "#30363d"},
            )

    html = net.generate_html()
    fix_css = (
        "<style>"
        "html,body{height:100%!important;margin:0!important;padding:0!important;overflow:hidden!important;}"
        "#mynetwork{width:100%!important;height:100vh!important;background:#0d1117!important;}"
        "</style>"
    )
    html = html.replace("</head>", fix_css + "</head>")
    components.html(html, height=780, scrolling=False)

# =========================================
# 8. PAGE CONFIG & STYLES
# =========================================
st.set_page_config(
    page_title="Swisscom Graph RAG",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@300;400;500&display=swap');
html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
[data-testid="stAppViewContainer"] { background: #0d1117; color: #c9d1d9; }
[data-testid="stSidebar"] { background: #161b22 !important; border-right: 1px solid #21262d; }
[data-testid="stSidebar"] * { color: #c9d1d9 !important; }
div[data-testid="stSidebar"] .stButton button {
    width: 100%; text-align: left; background: transparent; border: none;
    border-radius: 6px; color: #8b949e !important;
    font-family: 'IBM Plex Mono', monospace; font-size: 13px;
    padding: 8px 12px; margin-bottom: 2px; transition: all 0.15s;
}
div[data-testid="stSidebar"] .stButton button:hover {
    background: #21262d !important; color: #f0f6fc !important;
}
[data-testid="stChatMessage"] {
    background: #161b22 !important; border: 1px solid #21262d;
    border-radius: 8px; margin-bottom: 8px;
}
[data-testid="stChatInput"] {
    background: #161b22 !important; border: 1px solid #30363d !important;
    border-radius: 8px !important; color: #c9d1d9 !important;
}
[data-testid="stChatInputSubmitButton"] { color: #58a6ff !important; }
h1, h2, h3 {
    font-family: 'IBM Plex Mono', monospace !important;
    color: #f0f6fc !important; letter-spacing: -0.02em;
}
h1 { font-size: 1.4rem !important; border-bottom: 1px solid #21262d; padding-bottom: 0.5rem; }
[data-testid="stExpander"] { background: #161b22; border: 1px solid #21262d; border-radius: 6px; }
[data-testid="stSpinner"] { color: #58a6ff !important; }
.stCaption { color: #6e7681 !important; font-family: 'IBM Plex Mono', monospace; font-size: 11px; }
[data-testid="stSelectbox"] > div > div {
    background: #161b22 !important; border-color: #30363d !important; color: #c9d1d9 !important;
}
[data-testid="stMetricValue"] { color: #58a6ff !important; font-family: 'IBM Plex Mono', monospace; }
[data-testid="stMetricLabel"] { color: #8b949e !important; }
/* Sidebar toggle button — make it always visible */
[data-testid="collapsedControl"] {
    display: flex !important;
    visibility: visible !important;
    background: #161b22 !important;
    border: 1px solid #21262d !important;
    border-radius: 0 6px 6px 0 !important;
    color: #c9d1d9 !important;
}
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
/* keep header visible so sidebar toggle works */
header[data-testid="stHeader"] { background: #0d1117 !important; }
</style>
""", unsafe_allow_html=True)

# =========================================
# 9. LOAD ALL RESOURCES AT STARTUP
# =========================================
if "page" not in st.session_state:
    st.session_state.page = "chat"
if "messages" not in st.session_state:
    st.session_state.messages = []
if "top_nodes" not in st.session_state:
    st.session_state.top_nodes = []
embed_tokenizer, embed_model, device = load_embed_model()
llm_tok, llm_mod = load_llm()
G, embeddings, id_to_item = build_graph(
    embed_tokenizer, embed_model, device, FAQ_PATH, INFO_PATH
)

# =========================================
# 10. SIDEBAR
# =========================================
with st.sidebar:
    st.markdown("### 📡 Swisscom RAG")
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    if st.button("💬 Chatbot", key="nav_chat"):
        st.session_state.page = "chat"
    if st.button("🕸️ Knowledge Graph", key="nav_graph"):
        st.session_state.page = "graph"

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
    st.markdown("---")

    n_qa   = sum(1 for _, d in G.nodes(data=True) if d.get("type") == "qa")
    n_info = sum(1 for _, d in G.nodes(data=True) if d.get("type") == "company_info")
    n_cat  = sum(1 for _, d in G.nodes(data=True) if d.get("type") == "category")
    n_tag  = sum(1 for _, d in G.nodes(data=True) if d.get("type") == "tag")

    st.markdown(
        "<div style='font-family:IBM Plex Mono,monospace;font-size:11px;"
        "color:#6e7681;margin-bottom:8px'>GRAPH STATS</div>",
        unsafe_allow_html=True,
    )
    col1, col2 = st.columns(2)
    col1.metric("Nodes", len(G.nodes))
    col2.metric("Edges", len(G.edges))
    st.markdown(
        f"<div style='font-family:IBM Plex Mono,monospace;font-size:11px;color:#8b949e;line-height:2'>"
        f"Q&amp;A &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<span style='color:#00ffcc'>■</span> {n_qa}<br>"
        f"Info &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<span style='color:#66aaff'>■</span> {n_info}<br>"
        f"Category <span style='color:#ffcc00'>■</span> {n_cat}<br>"
        f"Tag &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<span style='color:#ff6666'>■</span> {n_tag}"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown(
        f"<div style='font-family:IBM Plex Mono,monospace;font-size:10px;color:#6e7681'>"
        f"embed: MiniLM-L6-v2<br>llm: Qwen2.5-1.5B-Instruct<br>"
        f"threshold: {SIMILARITY_THRESHOLD}<br>device: {device}</div>",
        unsafe_allow_html=True,
    )

# =========================================
# 11. CHAT PAGE
# =========================================
if st.session_state.page == "chat":
    st.markdown("## 💬 Chatbot")

    if not st.session_state.messages:
        st.markdown(
            "<div style='text-align:center;padding:3rem 0;color:#6e7681;"
            "font-family:IBM Plex Mono,monospace;font-size:13px'>"
            "Ask anything about Swisscom —<br>plans, troubleshooting, network, roaming…"
            "</div>",
            unsafe_allow_html=True,
        )
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask a question about Swisscom…")

    if user_input:
        # Show user message immediately
        with st.chat_message("user"):
            st.markdown(user_input)
        st.session_state.messages.append({"role": "user", "content": user_input})

        # Search graph
        with st.spinner("Searching knowledge graph…"):
            expanded, top_nodes = query_graph(
                user_input, embed_tokenizer, embed_model, device, G
            )
            st.session_state.top_nodes = top_nodes

        retrieved_items = [id_to_item[n] for n in top_nodes if n in id_to_item]

        # Generate and stream answer inline
        with st.spinner("Qwen is thinking…"):
            answer = generate_answer(user_input, retrieved_items, llm_tok, llm_mod)

        if not answer:
            answer = "I could not generate an answer. Please try rephrasing your question."

        # Show assistant message immediately
        with st.chat_message("assistant"):
            st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})

        with st.expander(f"🔍 {len(expanded)} graph nodes retrieved"):
            for n in expanded:
                ntype  = G.nodes[n].get("type", "?")
                nlabel = G.nodes[n].get("label", n)
                st.markdown(f"- `{ntype}` · {nlabel[:80]}")

# =========================================
# 12. GRAPH PAGE
# =========================================
elif st.session_state.page == "graph":
    st.markdown("## 🕸️ Knowledge Graph")

    ctrl1, ctrl2, ctrl3 = st.columns([2, 2, 1])
    with ctrl1:
        filter_type = st.selectbox(
            "Filter by node type",
            ["All", "qa", "company_info", "category", "tag",
             "usage_page", "instructional_guide", "data_offering"],
            index=0,
        )
    with ctrl2:
        max_nodes = st.selectbox("Max nodes displayed", [100, 200, 300, 500, 800, 1000, 1500, 2000], index=1)
    with ctrl3:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        show_hl = st.checkbox("Show last query", value=True)

    st.markdown(
        "<div style='font-family:IBM Plex Mono,monospace;font-size:11px;color:#6e7681;margin-bottom:8px'>"
        "<span style='color:#00ff88'>■</span> Query match &nbsp;"
        "<span style='color:#00ffcc'>■</span> Q&amp;A &nbsp;"
        "<span style='color:#66aaff'>■</span> Company info &nbsp;"
        "<span style='color:#ffcc00'>■</span> Category &nbsp;"
        "<span style='color:#ff6666'>■</span> Tag &nbsp;"
        "<span style='color:#aa66ff'>■</span> Usage page &nbsp;"
        "<span style='color:#ff9933'>■</span> Guide &nbsp;"
        "<span style='color:#ff66aa'>■</span> Data offering"
        "</div>",
        unsafe_allow_html=True,
    )

    render_graph(
        G,
        highlight_nodes=st.session_state.get("top_nodes") if show_hl else None,
        filter_type=None if filter_type == "All" else filter_type,
        max_nodes=max_nodes,
    )