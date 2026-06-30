# ============================================================
# Step 1: Benchmark fine-tuned Apertus on test.jsonl
# ============================================================
# pip install torch transformers peft bitsandbytes tqdm
#
# Runs all test questions through fine-tuned Apertus,
# records answers + latency, saves to CSV.

import json
import time
import csv
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# --- CONFIG ---
TEST_FILE = "test.jsonl"
OUTPUT_CSV = "bench_finetuned_results.csv"
FT_BASE_MODEL = "swiss-ai/Apertus-8B-Instruct-2509"
FT_ADAPTER_PATH = "./apertus-swisscom-lora"
SYSTEM_PROMPT = "You are a helpful Swisscom support assistant. Answer clearly, briefly, and accurately."
MAX_EXAMPLES = None  # set to e.g. 50 for a quick test

# --- LOAD MODEL ---
print("Loading fine-tuned Apertus model...")
tokenizer = AutoTokenizer.from_pretrained(FT_ADAPTER_PATH, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    FT_BASE_MODEL,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    ),
    device_map="auto",
    trust_remote_code=True,
)
model = PeftModel.from_pretrained(model, FT_ADAPTER_PATH)
model.eval()
print("Model loaded!\n")


def get_answer(question: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt", add_special_tokens=False).to(model.device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.8,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
        )

    response = output[0][len(inputs.input_ids[0]):]
    answer = tokenizer.decode(response, skip_special_tokens=True)

    for marker in ["Deliberation:", "Tool Capabilities:", "\nUser:", "\nAssistant:"]:
        if marker in answer:
            answer = answer.split(marker)[0]

    return answer.strip()


# --- LOAD TEST DATA ---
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

# --- RUN ---
results = []
for item in tqdm(test_data, desc="Fine-tuned Apertus"):
    start = time.time()
    try:
        answer = get_answer(item["question"])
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

# --- SAVE ---
with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

avg_latency = sum(r["latency_s"] for r in results) / len(results)
print(f"\nDone! Results saved to {OUTPUT_CSV}")
print(f"Average latency: {avg_latency:.3f}s per question")
print(f"Total time: {sum(r['latency_s'] for r in results):.1f}s")
