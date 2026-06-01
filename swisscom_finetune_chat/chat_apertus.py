import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "swiss-ai/Apertus-8B-Instruct-2509"

device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
)

tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.pad_token_id

model.to(device)
model.eval()

SYSTEM_PROMPT = (
    "You are a helpful Swisscom support assistant. "
    "Answer clearly, briefly, and accurately. "
    "Do not include role labels or internal reasoning."
)

history = [{"role": "system", "content": SYSTEM_PROMPT}]


def clean_answer(answer: str) -> str:
    answer = answer.replace("<think>", "").replace("</think>", "").strip()

    stop_markers = [
        "\nuser",
        "\nassistant",
        "\nUser",
        "\nAssistant",
        "User:",
        "Assistant:",
    ]
    for marker in stop_markers:
        if marker in answer:
            answer = answer.split(marker)[0].strip()

    while "\n\n\n" in answer:
        answer = answer.replace("\n\n\n", "\n\n")

    return answer.strip()


while True:
    user_input = input("You: ").strip()
    if user_input.lower() in {"exit", "quit"}:
        break
    if not user_input:
        continue

    history.append({"role": "user", "content": user_input})

    text = tokenizer.apply_chat_template(
        history,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer([text], return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=120,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            do_sample=False,
            repetition_penalty=1.05,
            no_repeat_ngram_size=3,
        )

    new_tokens = outputs[0][len(inputs.input_ids[0]):]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
    answer = clean_answer(answer)

    print("Apertus:", answer)
    history.append({"role": "assistant", "content": answer})