import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = "./qwen_swisscom_lora/final"

device = "mps" if torch.backends.mps.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    dtype=torch.float32,
)

model.to(device)

history = [{"role": "system", "content": "You are a helpful Swisscom support assistant."}]

while True:
    user_input = input("You: ")
    if user_input.lower() in {"exit", "quit"}:
        break

    history.append({"role": "user", "content": user_input})

    text = tokenizer.apply_chat_template(
        history,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer([text], return_tensors="pt").to(device)
    outputs = model.generate(**inputs, max_new_tokens=200, pad_token_id=tokenizer.eos_token_id)

    new_tokens = outputs[0][len(inputs.input_ids[0]):]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True)

    print("Qwen FT:", answer)
    history.append({"role": "assistant", "content": answer})