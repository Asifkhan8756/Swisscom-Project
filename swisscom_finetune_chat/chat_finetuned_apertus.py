import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "swiss-ai/Apertus-8B-Instruct-2509"
ADAPTER_PATH = "./apertus_swisscom_lora/final"

device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH)

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
)

model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)

tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.pad_token_id

model.to(device)
model.eval()

SYSTEM_PROMPT = (
    "You are a Swisscom support assistant. "
    "Answer clearly, briefly, and accurately. "
    "For greetings, respond naturally and briefly. "
    "For Swisscom-related questions, give one final answer only. "
    "Do not include role labels, internal reasoning, think tags, code blocks, or LaTeX. "
    "If you are unsure, say you do not know."
)

history = [{"role": "system", "content": SYSTEM_PROMPT}]


def is_greeting(text: str) -> bool:
    text = text.strip().lower()
    return text in {
        "hi", "hello", "hey", "hii", "hey there",
        "good morning", "good afternoon", "good evening"
    }


def generate_simple_greeting() -> str:
    return "Hello! How can I help you with Swisscom services today?"


def clean_answer(answer: str) -> str:
    answer = answer.replace("<think>", "").replace("</think>", "").strip()

    stop_markers = [
        "\nuser",
        "\nassistant",
        "\nUser",
        "\nAssistant",
        "User:",
        "Assistant:",
        "```",
    ]
    for marker in stop_markers:
        if marker in answer:
            answer = answer.split(marker)[0].strip()

    while "\n\n\n" in answer:
        answer = answer.replace("\n\n\n", "\n\n")

    lines = answer.splitlines()
    cleaned_lines = []
    seen = set()
    for line in lines:
        key = line.strip().lower()
        if key and key in seen:
            break
        if key:
            seen.add(key)
        cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


def generate_reply(history, max_tokens=120):
    text = tokenizer.apply_chat_template(
        history,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer([text], return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            do_sample=False,
            repetition_penalty=1.05,
            no_repeat_ngram_size=3,
        )

    new_tokens = outputs[0][len(inputs.input_ids[0]):]
    raw_answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
    print("\nRAW OUTPUT:", repr(raw_answer), "\n")
    answer = clean_answer(raw_answer)

    if not answer:
        answer = "I do not know."

    return answer


while True:
    user_input = input("You: ").strip()
    if user_input.lower() in {"exit", "quit"}:
        break
    if not user_input:
        continue

    if is_greeting(user_input):
        answer = generate_simple_greeting()
        print("Apertus FT:", answer)
        continue

    history.append({"role": "user", "content": user_input})
    answer = generate_reply(history, max_tokens=120)

    print("Apertus FT:", answer)
    history.append({"role": "assistant", "content": answer})