# pip install torch transformers peft bitsandbytes
#
# Chat with your fine-tuned Swisscom model
# Type your question, get an answer. Type 'quit' to exit.

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# --- CONFIG ---
BASE_MODEL = "swiss-ai/Apertus-8B-Instruct-2509"
ADAPTER_PATH = "./apertus-swisscom-lora"
SYSTEM_PROMPT = "You are a helpful Swisscom support assistant. Answer clearly, briefly, and accurately."

# --- LOAD ---
print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    ),
    device_map="auto",
    trust_remote_code=True,
)

model = PeftModel.from_pretrained(model, ADAPTER_PATH)
model.eval()
print("Model loaded! Start chatting.\n")

# --- CHAT LOOP ---
history = []

while True:
    question = input("You: ").strip()
    if question.lower() in ("quit", "exit", "q"):
        print("Bye!")
        break
    if not question:
        continue

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    # include last 3 turns for context
    for h in history[-3:]:
        messages.append({"role": "user", "content": h["q"]})
        messages.append({"role": "assistant", "content": h["a"]})
    messages.append({"role": "user", "content": question})

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt", add_special_tokens=False).to(model.device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.8,
            top_p=0.9,
            do_sample=True,
        )

    answer = tokenizer.decode(output[0][len(inputs.input_ids[0]):], skip_special_tokens=True)
    answer = answer.split("Deliberation:")[0].split("Tool Capabilities:")[0].strip()
    print(f"\nSwisscom Bot: {answer}\n")

    history.append({"q": question, "a": answer})