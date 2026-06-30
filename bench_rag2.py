# ============================================================
# Step 2: Benchmark Graph RAG on test.jsonl
# ============================================================
# pip install torch transformers networkx scikit-learn tqdm numpy
#
# This extracts the Graph RAG pipeline from your app.py
# and runs it standalone (no Streamlit needed).
#
# Make sure data/qna_data.json and data/master.json exist
# (same paths as your app.py uses)

import json
import time
import csv
import os
import pickle
import numpy as np
import networkx as nx
import torch
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM

# --- CONFIG (same as your app.py) ---
TEST_FILE = "test.jsonl"
OUTPUT_CSV = "bench_rag_results.csv"
FAQ_PATH = "data/qna_data.json"
INFO_PATH = "data/master.json"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SIMILARITY_THRESHOLD = 0.75
TOP_K = 3
BATCH_SIZE = 64
MAX_NEW_TOKENS = 128
LLM_TEMPERATURE = 0.3
EMBEDDING_CACHE_FILE = "embeddings_cache.pkl"
MAX_EXAMPLES = None  # set to e.g. 50 for a quick test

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

# ============================================================
# HELPER FUNCTIONS (extracted from your app.py)
# ============================================================

def get_node_text(item: dict) -> str:
    if "question" in item and "answer" in item:
        return f"{item['question']} {item['answer']}"
    elif "title" in item and "content" in item:
        return f"{item['title']} {item['content']}"
    return " ".join(str(v) for v in item.values() if isinstance(v, str))


def _masked_mean_pool(token_embeddings, attention_mask):
    mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    summed = torch.sum(token_embeddings * mask_expanded, dim=1)
    counts = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
    return (summed / counts).cpu().numpy()


def _batch_embed(texts, tokenizer, model, device):
    all_embeddings = []
    with torch.no_grad():
        for i in range(0, len(texts), BATCH_SIZE):
            batch = texts[i : i + BATCH_SIZE]
            inputs = tokenizer(
                batch, padding=True, truncation=True,
                max_length=256, return_tensors="pt",
            ).to(device)
            outputs = model(**inputs)
            batch_emb = _masked_mean_pool(outputs.last_hidden_state, inputs["attention_mask"])
            all_embeddings.append(batch_emb)
    return np.vstack(all_embeddings)


def _embed_single(text, tokenizer, model, device):
    return _batch_embed([text], tokenizer, model, device)[0]


# ============================================================
# LOAD MODELS
# ============================================================

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading embedding model...")
embed_tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
embed_model = AutoModel.from_pretrained(EMBEDDING_MODEL)
embed_model.eval()
embed_model.to(device)

print(f"Loading LLM: {LLM_MODEL}...")
llm_tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
llm_model = AutoModelForCausalLM.from_pretrained(
    LLM_MODEL,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    low_cpu_mem_usage=True,
)
llm_model.to(device)
llm_model.eval()

# ============================================================
# BUILD KNOWLEDGE GRAPH
# ============================================================

print("Loading knowledge base...")
with open(FAQ_PATH, "r", encoding="utf-8") as f:
    faq_data = json.load(f)
with open(INFO_PATH, "r", encoding="utf-8") as f:
    info_data = json.load(f)
all_data = faq_data + info_data
print(f"Loaded {len(faq_data)} FAQ + {len(info_data)} info = {len(all_data)} total records")

print("Building knowledge graph...")
G = nx.Graph()
node_ids = []
texts = []
id_to_item = {}

for item in all_data:
    node_id = item["id"]
    node_type = item.get("type", "qa")
    label = item.get("question") or item.get("title") or node_id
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

# Embeddings (use cache if available)
if os.path.exists(EMBEDDING_CACHE_FILE):
    print(f"Loading cached embeddings from {EMBEDDING_CACHE_FILE}...")
    with open(EMBEDDING_CACHE_FILE, "rb") as f:
        emb_matrix = pickle.load(f)
else:
    print("Computing embeddings...")
    emb_matrix = _batch_embed(texts, embed_tokenizer, embed_model, device)
    with open(EMBEDDING_CACHE_FILE, "wb") as f:
        pickle.dump(emb_matrix, f)

embeddings = {nid: emb for nid, emb in zip(node_ids, emb_matrix)}

# Similarity edges
print("Adding similarity edges...")
sim_matrix = cosine_similarity(emb_matrix)
rows, cols = np.where(np.triu(sim_matrix > SIMILARITY_THRESHOLD, k=1))
for r, c in zip(rows, cols):
    G.add_edge(node_ids[r], node_ids[c], weight=float(sim_matrix[r, c]), relation="similar_to")

G.graph["emb_matrix"] = emb_matrix
G.graph["node_ids"] = node_ids

print(f"Graph: {len(G.nodes)} nodes, {len(G.edges)} edges\n")

# ============================================================
# QUERY + GENERATION FUNCTIONS
# ============================================================

def query_graph(query: str) -> tuple[list[str], list[str]]:
    q_emb = _embed_single(query, embed_tokenizer, embed_model, device)
    sims = cosine_similarity([q_emb], G.graph["emb_matrix"])[0]
    top_idx = np.argpartition(sims, -TOP_K)[-TOP_K:]
    top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]
    top_nodes = [G.graph["node_ids"][i] for i in top_idx]
    expanded = set(top_nodes)
    for n in top_nodes:
        expanded.update(G.neighbors(n))
    return list(expanded), top_nodes


def generate_answer(user_query: str, retrieved_items: list[dict]) -> str:
    context_parts = []
    for item in retrieved_items:
        if "question" in item and "answer" in item:
            context_parts.append(f"Q: {item['question']}\nA: {item['answer']}")
        elif "title" in item and "content" in item:
            context_parts.append(f"{item['title']}:\n{item['content']}")
    context = "\n\n---\n\n".join(context_parts) if context_parts else "No specific context retrieved."

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context from the Swisscom knowledge base:\n\n{context}\n\nQuestion: {user_query}"},
    ]

    tokenized = llm_tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True,
    )
    input_ids = tokenized["input_ids"].to(llm_model.device)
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


def get_rag_answer(question: str) -> str:
    """Full Graph RAG pipeline: retrieve → generate."""
    expanded, top_nodes = query_graph(question)
    retrieved_items = [id_to_item[n] for n in top_nodes if n in id_to_item]
    answer = generate_answer(question, retrieved_items)
    if not answer:
        answer = "I could not generate an answer."
    return answer

# ============================================================
# LOAD TEST DATA
# ============================================================

print("Loading test data...")
test_data = []
with open(TEST_FILE, "r") as f:
    for line in f:
        entry = json.loads(line.strip())
        messages = entry["messages"]
        question, ground_truth = None, None
        for msg in messages:
            if msg["role"] == "user":
                question = msg["content"]
            elif msg["role"] == "assistant":
                ground_truth = msg["content"]
        if question and ground_truth:
            test_data.append({"question": question, "ground_truth": ground_truth})

if MAX_EXAMPLES:
    test_data = test_data[:MAX_EXAMPLES]

print(f"Running {len(test_data)} questions...\n")

# ============================================================
# RUN BENCHMARK
# ============================================================

results = []
for item in tqdm(test_data, desc="Graph RAG"):
    start = time.time()
    try:
        answer = get_rag_answer(item["question"])
    except Exception as e:
        answer = f"[ERROR: {e}]"
    latency = time.time() - start

    results.append({
        "question": item["question"],
        "ground_truth": item["ground_truth"],
        "answer": answer,
        "latency_s": round(latency, 3),
        "answer_length": len(answer.split()),
    })

# ============================================================
# SAVE RESULTS
# ============================================================

with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

avg_latency = sum(r["latency_s"] for r in results) / len(results)
print(f"\nDone! Results saved to {OUTPUT_CSV}")
print(f"Average latency: {avg_latency:.3f}s per question")
print(f"Total time: {sum(r['latency_s'] for r in results):.1f}s")
