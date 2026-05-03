from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "Qwen/Qwen3.5-0.8B"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto",
)


history = [{"role": "system", "content": "You are a helpful Swisscom support assistant."}]

while True:
    user_input = input("You: ")
    if user_input.lower() in {"exit", "quit"}:
        break

    history.append({"role": "user", "content": user_input})

    text = tokenizer.apply_chat_template(
        history,
        tokenize=False,
        add_generation_prompt=True
    )
    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    outputs = model.generate(**inputs, max_new_tokens=256, pad_token_id=tokenizer.eos_token_id)
    new_tokens = outputs[0][len(inputs.input_ids[0]):]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True)

    print("Qwen:", answer)
    history.append({"role": "assistant", "content": answer})