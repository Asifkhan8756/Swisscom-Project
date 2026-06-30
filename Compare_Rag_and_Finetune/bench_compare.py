# ============================================================
# Step 3: Compare fine-tuned vs RAG results
# ============================================================
# pip install sentence-transformers pandas numpy
#
# Loads both result CSVs, scores with semantic similarity,
# generates comparison report + merged CSV.

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, util
from tqdm import tqdm

# --- CONFIG ---
FT_CSV = "bench_finetuned_results.csv"
RAG_CSV = "bench_rag_results.csv"
OUTPUT_CSV = "benchmark_comparison.csv"
OUTPUT_REPORT = "benchmark_report.txt"

# --- LOAD SIMILARITY MODEL ---
print("Loading similarity model for scoring...")
sim_model = SentenceTransformer("all-MiniLM-L6-v2")

def semantic_similarity(answer: str, ground_truth: str) -> float:
    if not answer.strip() or "[ERROR" in answer:
        return 0.0
    emb_a = sim_model.encode(str(answer), convert_to_tensor=True)
    emb_b = sim_model.encode(str(ground_truth), convert_to_tensor=True)
    return float(util.cos_sim(emb_a, emb_b)[0][0])

# --- LOAD RESULTS ---
print("Loading results...")
ft_df = pd.read_csv(FT_CSV)
rag_df = pd.read_csv(RAG_CSV)

assert len(ft_df) == len(rag_df), f"Mismatch: fine-tuned has {len(ft_df)} rows, RAG has {len(rag_df)} rows"
total = len(ft_df)
print(f"Comparing {total} questions...\n")

# --- SCORE BOTH ---
print("Scoring fine-tuned answers...")
ft_scores = []
for _, row in tqdm(ft_df.iterrows(), total=total, desc="Scoring FT"):
    ft_scores.append(semantic_similarity(row["answer"], row["ground_truth"]))

print("Scoring RAG answers...")
rag_scores = []
for _, row in tqdm(rag_df.iterrows(), total=total, desc="Scoring RAG"):
    rag_scores.append(semantic_similarity(row["answer"], row["ground_truth"]))

# --- BUILD COMPARISON ---
comparison = pd.DataFrame({
    "question": ft_df["question"],
    "ground_truth": ft_df["ground_truth"],
    "ft_answer": ft_df["answer"],
    "ft_similarity": [round(s, 4) for s in ft_scores],
    "ft_latency_s": ft_df["latency_s"],
    "ft_answer_length": ft_df["answer_length"],
    "rag_answer": rag_df["answer"],
    "rag_similarity": [round(s, 4) for s in rag_scores],
    "rag_latency_s": rag_df["latency_s"],
    "rag_answer_length": rag_df["answer_length"],
})

comparison["ft_wins"] = (comparison["ft_similarity"] > comparison["rag_similarity"]).astype(int)
comparison["rag_wins"] = (comparison["rag_similarity"] > comparison["ft_similarity"]).astype(int)

comparison.to_csv(OUTPUT_CSV, index=False)
print(f"\nComparison saved to {OUTPUT_CSV}")

# --- STATS ---
ft_times = ft_df["latency_s"].values
rag_times = rag_df["latency_s"].values
ft_lengths = ft_df["answer_length"].values
rag_lengths = rag_df["answer_length"].values

ft_high = sum(1 for s in ft_scores if s >= 0.8)
ft_mid = sum(1 for s in ft_scores if 0.5 <= s < 0.8)
ft_low = sum(1 for s in ft_scores if s < 0.5)
rag_high = sum(1 for s in rag_scores if s >= 0.8)
rag_mid = sum(1 for s in rag_scores if 0.5 <= s < 0.8)
rag_low = sum(1 for s in rag_scores if s < 0.5)

ft_win_count = int(comparison["ft_wins"].sum())
rag_win_count = int(comparison["rag_wins"].sum())
ties = total - ft_win_count - rag_win_count

# --- REPORT ---
report = f"""
{'='*60}
BENCHMARK REPORT: Fine-tuned Apertus vs Graph RAG
{'='*60}

Test set: {total} questions from test.jsonl
Scoring: cosine semantic similarity (0-1) against ground truth
  0.8+ = high quality answer
  0.5-0.8 = partial match
  <0.5 = poor / wrong answer

--- ACCURACY (semantic similarity to ground truth) ---

                    Fine-tuned      Graph RAG
Mean similarity:    {np.mean(ft_scores):.4f}          {np.mean(rag_scores):.4f}
Median similarity:  {np.median(ft_scores):.4f}          {np.median(rag_scores):.4f}
Std deviation:      {np.std(ft_scores):.4f}          {np.std(rag_scores):.4f}

High (>=0.8):       {ft_high}/{total} ({100*ft_high/total:.1f}%)    {rag_high}/{total} ({100*rag_high/total:.1f}%)
Medium (0.5-0.8):   {ft_mid}/{total} ({100*ft_mid/total:.1f}%)    {rag_mid}/{total} ({100*rag_mid/total:.1f}%)
Low (<0.5):         {ft_low}/{total} ({100*ft_low/total:.1f}%)    {rag_low}/{total} ({100*rag_low/total:.1f}%)

--- SPEED (seconds per answer) ---

                    Fine-tuned      Graph RAG
Mean latency:       {np.mean(ft_times):.3f}s          {np.mean(rag_times):.3f}s
Median latency:     {np.median(ft_times):.3f}s          {np.median(rag_times):.3f}s
Min latency:        {np.min(ft_times):.3f}s          {np.min(rag_times):.3f}s
Max latency:        {np.max(ft_times):.3f}s          {np.max(rag_times):.3f}s
Total time:         {np.sum(ft_times):.1f}s           {np.sum(rag_times):.1f}s

--- ANSWER LENGTH (words) ---

                    Fine-tuned      Graph RAG
Mean length:        {np.mean(ft_lengths):.1f}           {np.mean(rag_lengths):.1f}
Median length:      {np.median(ft_lengths):.1f}           {np.median(rag_lengths):.1f}

--- HEAD-TO-HEAD ---

Fine-tuned wins:    {ft_win_count}/{total} ({100*ft_win_count/total:.1f}%)
Graph RAG wins:     {rag_win_count}/{total} ({100*rag_win_count/total:.1f}%)
Ties:               {ties}/{total} ({100*ties/total:.1f}%)

{'='*60}
"""

print(report)

with open(OUTPUT_REPORT, "w") as f:
    f.write(report)

# --- BEST / WORST EXAMPLES ---
print("--- TOP 5: FINE-TUNED DID BEST (biggest gap over RAG) ---\n")
comparison["ft_gap"] = comparison["ft_similarity"] - comparison["rag_similarity"]
for _, row in comparison.nlargest(5, "ft_gap").iterrows():
    print(f"Q: {row['question'][:80]}...")
    print(f"  FT: {row['ft_similarity']}  |  RAG: {row['rag_similarity']}  |  gap: +{row['ft_gap']:.4f}")
    print()

print("--- TOP 5: RAG DID BEST (biggest gap over fine-tuned) ---\n")
comparison["rag_gap"] = comparison["rag_similarity"] - comparison["ft_similarity"]
for _, row in comparison.nlargest(5, "rag_gap").iterrows():
    print(f"Q: {row['question'][:80]}...")
    print(f"  FT: {row['ft_similarity']}  |  RAG: {row['rag_similarity']}  |  gap: +{row['rag_gap']:.4f}")
    print()

print("--- TOP 5: BOTH STRUGGLED (lowest combined score) ---\n")
comparison["combined"] = comparison["ft_similarity"] + comparison["rag_similarity"]
for _, row in comparison.nsmallest(5, "combined").iterrows():
    print(f"Q: {row['question'][:80]}...")
    print(f"  FT: {row['ft_similarity']}  |  RAG: {row['rag_similarity']}")
    print()

print(f"\nFull report: {OUTPUT_REPORT}")
print(f"Full data: {OUTPUT_CSV}")
