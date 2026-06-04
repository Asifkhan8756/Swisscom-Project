# pip install torch transformers datasets peft bitsandbytes trl accelerate
#
# Run on Google Colab (free T4 GPU) or any machine with 16GB+ VRAM
# If OOM: set BATCH_SIZE = 1 and GRADIENT_ACCUMULATION = 8
#
# Put train.jsonl and test.jsonl in the same folder as this script

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

# --- CONFIG ---
MODEL_NAME = "swiss-ai/Apertus-8B-Instruct-2509"
TRAIN_FILE = "train.jsonl"
TEST_FILE = "test.jsonl"
OUTPUT_DIR = "./apertus-swisscom-lora"

NUM_EPOCHS = 3
BATCH_SIZE = 2
GRADIENT_ACCUMULATION = 4
LEARNING_RATE = 2e-4
MAX_SEQ_LENGTH = 1024

# --- TOKENIZER ---
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id

# --- MODEL (4-bit quantized) ---
print("Loading model in 4-bit...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    ),
    device_map="auto",
    trust_remote_code=True,
)
model = prepare_model_for_kbit_training(model)
model.config.use_cache = False

# --- LoRA ---
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)

# --- DATASET ---
print("Loading dataset...")
dataset = load_dataset("json", data_files={"train": TRAIN_FILE, "test": TEST_FILE})

def format_chat(example):
    return {"text": tokenizer.apply_chat_template(example["messages"], tokenize=False, add_generation_prompt=False)}

train_dataset = dataset["train"].map(format_chat)
eval_dataset = dataset["test"].map(format_chat)
print(f"Train: {len(train_dataset)} examples | Eval: {len(eval_dataset)} examples")

# --- TRAINING CONFIG (SFTConfig = TrainingArguments + SFT params combined) ---
sft_config = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION,
    learning_rate=LEARNING_RATE,
    warmup_steps=10,
    lr_scheduler_type="cosine",
    optim="paged_adamw_8bit",
    bf16=True,
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    gradient_checkpointing=True,
    report_to="none",
)

# --- TRAIN ---
print("Starting training...")
trainer = SFTTrainer(
    model=model,
    args=sft_config,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    peft_config=lora_config,
    processing_class=tokenizer,
)

trainer.train()

# --- SAVE ---
print(f"Saving adapter to {OUTPUT_DIR}...")
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print("Done! Fine-tuned adapter saved.")