# Smallest Fully Open-Source Model For Quick Instructions



Aim: Explore and optimize fully open-source models for time-sensitive specialized tasks

Goal: Specialize the fully open-source Apertus Model (and possibly others) for answering Swisscom related questions, i.e.,
similarly to a customer-facing chatbot, and optimize it for running on low-computing ressources, e.g., raspberry pie



Possible steps:
• Build a Swisscom knowledge base from publicly-available data
• Prepare it for model fine-tuning
• Fine-tune models and evaluate their specialized and general capabilities
• Optimize inference compute-requirements and runtime
• Evaluate again
• Compare with different approaches


Expected outcomes:
- lightweight specialized model for rapid instructions, e.g., in case of a security alert
- Benchmark, comparisons, tradeoffs9




# 📡 Swisscom Graph RAG Assistant

Implementation of a **Graph-based Retrieval-Augmented Generation (Graph RAG)** system.

## 🧩 Files

### `knowledge_builder2.py`
Builds the knowledge graph using:
- semantic embeddings (MiniLM)
- similarity edges
- category and tag relationships  

Outputs an interactive graph (`graph.html`).

### `app2.py`
Streamlit app2 that provides:
- 💬 chatbot interface (Graph RAG retrieval)  
- 🕸️ interactive knowledge graph visualization  

---

## ▶️ How to Run

### 1. Install dependencies
```bash
pip install streamlit transformers torch networkx pyvis scikit-learn tqdm
```


### 2. Run Streamlit app2
```bash
streamlit run app2.py
```

### 3. (Optional) Build graph separately
```bash
python knowledge_builder2.py
```

## 📁 Data

Datasets are in the same directory:

- ```data.json``` (FAQ data)
- ```com_data.json``` (company/info data)


🚀 What it does
- Embeds knowledge using a lightweight model (all-MiniLM-L6-v2)
- Builds a graph with semantic + structural relationships
- Retrieves answers via Graph RAG (similarity + graph expansion)