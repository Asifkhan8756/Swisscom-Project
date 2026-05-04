import json
from pathlib import Path

INPUT_FILE = "data.json"
TRAIN_FILE = "train.jsonl"
TEST_FILE = "test.jsonl"

SYSTEM_PROMPT = "You are a helpful Swisscom support assistant. Answer clearly, briefly, and accurately."

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

examples = []
for item in data:
    q = item.get("question", "").strip()
    a = item.get("answer", "").strip()

    if not q or not a:
        continue

    examples.append({
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ]
    })

split_index = max(1, int(len(examples) * 0.9))
train_data = examples[:split_index]
test_data = examples[split_index:]

def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

write_jsonl(TRAIN_FILE, train_data)
write_jsonl(TEST_FILE, test_data)

print(f"Total examples: {len(examples)}")
print(f"Train examples: {len(train_data)}")
print(f"Test examples: {len(test_data)}")
print(f"Saved: {Path(TRAIN_FILE).resolve()}")
print(f"Saved: {Path(TEST_FILE).resolve()}")