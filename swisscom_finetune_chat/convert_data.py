import json
import random
from pathlib import Path

INPUT_FILE = "data.json"
TRAIN_FILE = "train.jsonl"
TEST_FILE = "test.jsonl"

SYSTEM_PROMPT = "You are a helpful Swisscom support assistant. Answer clearly, briefly, and accurately."


def normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


with open(INPUT_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

original_count = len(data)

seen = set()
examples = []
removed_duplicates = 0
removed_empty = 0

for item in data:
    q = item.get("question", "").strip()
    a = item.get("answer", "").strip()

    if not q or not a:
        removed_empty += 1
        continue

    q_norm = normalize_text(q)
    a_norm = normalize_text(a)

    duplicate_key = (q_norm, a_norm)

    if duplicate_key in seen:
        removed_duplicates += 1
        continue

    seen.add(duplicate_key)

    examples.append({
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ]
    })

# Optional: shuffle before splitting
random.seed(42)
random.shuffle(examples)

split_index = max(1, int(len(examples) * 0.9))
train_data = examples[:split_index]
test_data = examples[split_index:]

write_jsonl(TRAIN_FILE, train_data)
write_jsonl(TEST_FILE, test_data)

print(f"Original entries: {original_count}")
print(f"Cleaned entries: {len(examples)}")
print(f"Removed empty entries: {removed_empty}")
print(f"Removed duplicates: {removed_duplicates}")
print(f"Train examples: {len(train_data)}")
print(f"Test examples: {len(test_data)}")
print(f"Saved: {Path(TRAIN_FILE).resolve()}")
print(f"Saved: {Path(TEST_FILE).resolve()}")