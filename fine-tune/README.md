# Swisscom Fine-Tune Chat

This project fine-tunes a lightweight local Qwen model on Swisscom question-answer data and lets you compare:

- a **base local model**
- a **fine-tuned local model**
- and, conceptually, a **retrieval / Graph RAG** approach from the project slides

The training data is a Swisscom Q&A dataset stored as JSON records with fields such as `id`, `category`, `question`, `answer`, `language`, and `tags`. 

---

## Folder name

You can rename your folder to:

```bash
swisscom_finetune_chat
```

Example final structure:

```text
swisscom_finetune_chat/
├── qwen_env/
├── qwen_swisscom_lora/
├── chat_finetuned.py
├── chat_qwen.py
├── convert_data.py
├── data.json
├── finetune_qwen.py
├── test.jsonl
├── train.jsonl
└── README.md
```

---

## Project goal

The goal is to train a small local Swisscom support assistant that can answer Swisscom-related questions using a fine-tuned lightweight open model.

This fits the broader project goal shown in the slides:

- build a lightweight instruction system
- work under low-compute constraints
- compare fine-tuning with Graph RAG / structured retrieval   

---

## What was done

### 1. Collected Swisscom support data

The original dataset contains Swisscom-related support and product questions with answers across domains such as internet and mobile. The uploaded JSON clearly stores question-answer examples plus metadata like category and tags. 

### 2. Converted JSON into fine-tuning format

The source `data.json` was converted into `train.jsonl` and `test.jsonl` using chat-style examples:

```json
{"messages":[
  {"role":"system","content":"You are a helpful Swisscom support assistant. Answer clearly, briefly, and accurately."},
  {"role":"user","content":"Can I use my own router with Swisscom?"},
  {"role":"assistant","content":"Yes, you can use a third-party router with Swisscom..."}
]}
```

### 3. Loaded a local Qwen model

A lightweight Qwen model was downloaded locally and run on a MacBook Air so it could be used offline after the first download.

### 4. Fine-tuned with LoRA

A LoRA-based fine-tuning pipeline was set up using:

- `transformers`
- `datasets`
- `trl`
- `peft`
- `torch`

### 5. Tested the fine-tuned model

The fine-tuned model was queried interactively and compared qualitatively against expected answers.

---

## Files in this project

### `data.json`
Main source dataset with Swisscom Q&A entries. Each item includes:

- `id`
- `category`
- `question`
- `answer`
- `language`
- `tags` 

### `convert_data.py`
Converts `data.json` into:

- `train.jsonl`
- `test.jsonl`

### `train.jsonl`
Training split in chat-format.

### `test.jsonl`
Evaluation split in chat-format.

### `chat_qwen.py`
Chats with the base Qwen model.

### `finetune_qwen.py`
Fine-tunes the Qwen model using the Swisscom dataset.

### `chat_finetuned.py`
Chats with the fine-tuned model saved in `qwen_swisscom_lora/final`.

### `qwen_swisscom_lora/`
Stores LoRA training outputs and the saved fine-tuned model artifacts.

---

## Environment setup

Create and activate a virtual environment:

```bash
python -m venv qwen_env
source qwen_env/bin/activate
```

Install required packages:

```bash
pip install --upgrade pip
pip install torch transformers accelerate datasets trl peft
```

Notes:

- On macOS, `source qwen_env/bin/activate` is the correct activation command.
- On MacBook Air, training can be slow due to limited memory.
- Optional speedup libraries were not installed, so the model falls back to standard PyTorch execution.

---

## Step-by-step usage

## Step 1: convert the dataset

Run:

```bash
python convert_data.py
```

This creates `train.jsonl` and `test.jsonl` from `data.json`.

---

## Step 2: chat with the base model

Run:

```bash
python chat_qwen.py
```

This tests the unfine-tuned base Qwen model.

Use this to establish a baseline before fine-tuning.

Example questions:

- `How do I activate my new Swisscom SIM card?`
- `Does Swisscom support eSIM?`
- `How do I check fiber availability?`

---

## Step 3: fine-tune the model

Run:

```bash
python finetune_qwen.py
```

This trains the model with LoRA on the Swisscom Q&A dataset.

### Fast test setup used during experimentation

For a faster local test, the training script can restrict training to a subset such as:

- 200 training examples
- 30 test examples

This is useful to verify that the pipeline works before running full training.

---

## Step 4: chat with the fine-tuned model

Run:

```bash
python chat_finetuned.py
```

This loads the saved fine-tuned model and lets you ask Swisscom-related questions interactively.

---

## Current training script design

The fine-tuning script currently uses:

- model: `Qwen/Qwen3.5-0.8B`
- LoRA target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`
- 1 epoch for quick testing
- batch size 1
- MPS if available, else CPU

A speed-optimized trial setup can include:

- `max_length=256`
- `eval_steps=100`
- `save_steps=200`
- training subset of 200 examples
- test subset of 30 examples

---

## Common issues and fixes

### 1. `ValueError: Please specify target_modules...`

Cause:
LoRA could not infer which model layers to patch.

Fix:
Set:

```python
target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
```

---

### 2. `expected device meta but got mps:0`

Cause:
The model was loaded with `device_map="auto"`, which is not suitable for this training setup on Mac.

Fix:
- remove `device_map="auto"`
- load the model normally
- move the full model to one device using `.to(device)`

---

### 3. Slow training

Cause:
MacBook Air hardware constraints and no optional fast attention libraries.

Ways to improve speed:

- reduce `max_length`
- evaluate less often
- save less often
- use a smaller subset first
- close other apps to free memory

---

### 4. Outdated world knowledge

The base local model answered outdated current-affairs questions incorrectly. This is expected because local models use fixed pretrained knowledge unless grounded with retrieval.

---

## Observations from testing

## 1. Base model works locally

The Qwen model downloaded and ran locally, which proves:

- local execution is possible
- chatting works offline after download
- a lightweight open model can run on a personal machine

## 2. Fine-tuning pipeline works

After fixing LoRA target modules and device setup, training started successfully and produced loss/gradient logs, which showed that the fine-tuning pipeline was functioning.

## 3. Fine-tuned model improved domain style

The fine-tuned model began responding in a more Swisscom-support style.

For example, it introduced itself as assisting with Swisscom services and stayed within the Swisscom support domain.

## 4. Fine-tuned model was still not reliably grounded

Even when tested on known in-domain questions, the model often:

- stayed on-topic
- answered in a Swisscom-like style
- but invented unsupported details

This happened for both:

- a training-style example about using your own router
- a test example about average call wait time

So the model learned **how to answer like Swisscom support**, but not always **what exact factual answer to give**.

---

## Main conclusions

### Conclusion 1: fine-tuning improved style more than factual precision

The small local LoRA run helped the model sound more like a Swisscom support assistant, but it did not guarantee exact reproduction of the dataset answers.

### Conclusion 2: limited-data local fine-tuning is not enough for reliable factual support

With:

- a small model
- 1 epoch
- a 200-example quick run
- no retrieval grounding

…the model still hallucinated some details.

### Conclusion 3: Graph RAG / retrieval remains important

The slides already compare fine-tuning and Graph RAG on answer quality, latency, resource efficiency, generalization, and interpretability.   

The fine-tuning experiment supports that comparison:

- **Fine-tuning** helps tone, style, and domain adaptation
- **Graph RAG / retrieval** is better for factual grounding, traceability, and reducing hallucinations

### Conclusion 4: best practical system is hybrid

The strongest system for this project would likely be:

- **fine-tuned lightweight model** for response style and task behavior
- **retrieval / Graph RAG** for accurate Swisscom facts

---

## Suggested presentation-ready findings

You can say:

> We successfully fine-tuned a lightweight local Qwen model on our Swisscom Q&A dataset using LoRA.
>
> The model learned the Swisscom support style, but factual reliability was still limited.
>
> This shows that fine-tuning alone is not enough for reliable support answers, especially with small local training. Retrieval-based grounding such as Graph RAG is still important.

You can also say:

> Fine-tuning improved how the model answers, but not always what it answers.

---

## Recommended next steps

### Better fine-tuning run

- remove the 200-example subset
- train on the full dataset
- try 2 or 3 epochs
- keep a shorter max length if possible

### Better evaluation

Evaluate on:

- exact training questions
- unseen test questions
- out-of-domain questions

Score outputs as:

- correct
- partially correct
- hallucinated
- unsupported

### Best system direction

Combine:

- local fine-tuned model
- structured Swisscom knowledge base
- Graph RAG / retrieval

This matches the slide direction of comparing fine-tuning and Graph RAG for a lightweight instruction system.   

---

## Example commands

### Convert data

```bash
python convert_data.py
```

### Run base model chat

```bash
python chat_qwen.py
```

### Fine-tune

```bash
python finetune_qwen.py
```

### Run fine-tuned chat

```bash
python chat_finetuned.py
```

---

## Final summary

This repository demonstrates a full local fine-tuning pipeline for a Swisscom support assistant:

1. start with structured Swisscom Q&A data
2. convert it into chat-format training examples
3. fine-tune a lightweight Qwen model locally with LoRA
4. test the fine-tuned assistant interactively
5. analyze strengths and limitations

The key outcome is that lightweight local fine-tuning is feasible, but reliable factual support still benefits strongly from retrieval grounding.
