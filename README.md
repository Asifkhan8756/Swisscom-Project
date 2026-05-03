# Smallest Fully Open-Source Model For Quick Instructions

**Aim:** Explore and optimize fully open-source models for time-sensitive specialized tasks

**Goal:** Specialize the fully open-source Apertus Model (and possibly others) for answering Swisscom related questions, i.e., similarly to a customer-facing chatbot, and optimize it for running on low-computing resources, e.g., Raspberry Pi

Possible steps:
- Build a Swisscom knowledge base from publicly-available data
- Prepare it for model fine-tuning
- Fine-tune models and evaluate their specialized and general capabilities
- Optimize inference compute-requirements and runtime
- Evaluate again
- Compare with different approaches

Expected outcomes:
- Lightweight specialized model for rapid instructions, e.g., in case of a security alert
- Benchmark, comparisons, tradeoffs

---

# 📡 Swisscom Graph RAG Assistant

Implementation of a **Graph-based Retrieval-Augmented Generation (Graph RAG)** system built on a Swisscom knowledge base, combining semantic graph traversal with an open-source LLM for customer-facing Q&A.

---

## 🧩 Files

### `graph_builder.py`
Builds the knowledge graph using:
- Masked mean-pool semantic embeddings (Qwen3-0.6B)
- Pairwise cosine similarity edges (threshold: 0.75)
- Structural category and tag relationships

Outputs an interactive graph (`graph.html`) and caches embeddings to `embeddings_cache.pkl` for fast reuse.

### `app.py`
Full Streamlit application providing:
- 💬 Chatbot interface with Graph RAG retrieval + LLM answer generation
- 🕸️ Interactive knowledge graph visualization with query highlighting
- Sidebar navigation, live graph stats, and node-type filtering

---

## ▶️ How to Run

### 1. Install dependencies
```bash
pip install streamlit transformers torch networkx pyvis scikit-learn tqdm
```

### 2. Run the Streamlit app
```bash
streamlit run app.py
```

### 3. (Optional) Build the graph separately
```bash
python graph_builder.py --faq data/qna_data.json --info data/com_data.json
```

---

## 📁 Data

Datasets are stored under `data/`:

- `data/qna_data.json` — FAQ entries (id, category, question, answer, tags)
- `data/com_data.json` — Company/info records (id, type, title, content)

---

## 🚀 What it does

- Embeds all knowledge base entries using a lightweight sentence embedding model (`all-MiniLM-L6-v2`)
- Builds a heterogeneous graph with three edge types: `belongs_to` (Q&A → category), `tagged_as` (Q&A → tag), and `similar_to` (semantic cosine similarity ≥ 0.75)
- At query time, embeds the user question, finds the top-k most similar nodes via cosine similarity, then expands the context by traversing graph neighbours
- Feeds the retrieved context + system prompt into a local LLM (`Qwen/Qwen2.5-1.5B-Instruct`) to generate a grounded answer

---

## 🖥️ app.py — Key Features

### Sidebar Navigation
Two pages accessible from the sidebar: **Chatbot** and **Knowledge Graph**. Live graph statistics (node and edge counts broken down by type) and model info are shown at the bottom of the sidebar.

### Chatbot Page
- Chat history persists within the session
- Each query runs a two-step pipeline: graph retrieval (near-instant) followed by LLM generation
- An expandable panel shows the full list of graph nodes retrieved for each query, including node type and label — useful for inspecting what context was passed to the model

### Knowledge Graph Page
- Interactive Pyvis graph rendered in-browser with ForceAtlas2 physics layout
- Nodes are colour-coded by type: Q&A (teal), company info (blue), category (yellow), tag (red), usage page (purple), guide (orange), data offering (pink)
- **Show last query** toggle highlights in green the nodes retrieved for the most recent chat question, making the RAG retrieval step visually traceable
- Filter by node type and control how many nodes are displayed (100–2000) for performance

### LLM Integration
- Uses `Qwen/Qwen2.5-1.5B-Instruct` loaded locally via HuggingFace Transformers
- System prompt constrains the model to Swisscom-domain answers only, instructs it to use the retrieved context, and tells it to reply in the user's language (relevant for Switzerland's multilingual context)
- Model loads at startup and is cached for the lifetime of the process — no reload between queries
- Embedding cache (`embeddings_cache.pkl`) persists to disk so the graph builds instantly on subsequent runs

---
