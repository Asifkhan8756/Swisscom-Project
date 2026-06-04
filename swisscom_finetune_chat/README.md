# Swisscom Fine-Tune Chat

This project builds a lightweight Swisscom support assistant by fine-tuning a small Qwen model on Swisscom question-answer data and serving the result through both terminal chat scripts and a Streamlit UI.

The current workflow covers:

- a **base local model** chat
- a **LoRA fine-tuned model** chat
- a **Streamlit interface** for the fine-tuned model
- and, as a broader project direction, comparison with **retrieval / Graph RAG**

---

## Project overview

The goal of this repository is to explore whether a **small open local language model** can be adapted into a Swisscom support assistant under **low-compute constraints**.

Instead of training a full model from scratch, the project starts from a pretrained Qwen model and fine-tunes it on Swisscom support-style question-answer data.

The main idea is:

1. collect Swisscom domain knowledge in structured form
2. convert it into supervised chat-format examples
3. fine-tune a lightweight model with LoRA
4. test the model locally
5. expose it through a Streamlit interface
6. analyze where fine-tuning helps and where it still fails

---

## Current project structure

```text
swisscom_finetune_chat/
├── qwen_env/
├── qwen_swisscom_lora/
│   └── final/
├── swisscom-podcast.png
├── app.py
├── chat_finetuned.py
├── chat_qwen.py
├── convert_data.py
├── data.json
├── finetune_qwen.py
├── test.jsonl
├── train.jsonl
├── swisscom_finetune_chat_colab.ipynb
└── README.md
```

---

## Main files

### `data.json`
Main Swisscom source dataset. Each record includes fields such as:

- `id`
- `category`
- `question`
- `answer`
- `language`
- `tags`

This is the original knowledge source used to build the fine-tuning splits.

---

### `convert_data.py`
Converts `data.json` into chat-style training files:

- `train.jsonl`
- `test.jsonl`

Each output row looks like:

```json
{"messages":[
  {"role":"system","content":"You are a helpful Swisscom support assistant. Answer clearly, briefly, and accurately."},
  {"role":"user","content":"Can I use my own router with Swisscom?"},
  {"role":"assistant","content":"Yes, you can use a third-party router with Swisscom..."}
]}
```

---

### `train.jsonl`
Training split in chat format.

---

### `test.jsonl`
Test split in chat format.

---

### `chat_qwen.py`
Runs the **base Qwen model** interactively from the terminal.

This is used as the baseline before fine-tuning.

---

### `finetune_qwen.py`
Fine-tunes the Qwen model using the Swisscom dataset and LoRA.

---

### `chat_finetuned.py`
Runs the **fine-tuned model** interactively from the terminal.

---

### `app.py`
Streamlit UI for the fine-tuned Swisscom assistant.

This gives the project a simple interactive demo interface with custom styling and branding.

---

### `qwen_swisscom_lora/final/`
Stores the saved LoRA fine-tuning output used by terminal chat and Streamlit.

---

## Dataset preparation

The dataset was prepared as supervised question-answer examples in chat format.

### Split used
The project used a **90/10 split**:

- **2617 training examples**
- **291 test examples**

The split was created from a total of **2908 examples**.

### Why this format was used
Raw JSON with question and answer fields is useful for storage, but fine-tuning works better when each row is converted into a full chat-style example with:

- a **system message**
- a **user question**
- an **assistant answer**

This helps the model learn not just facts, but also the intended support behavior and answer style.

---

## Model choice

The project uses a **lightweight Qwen model** as the base model for local experimentation.

A small model was chosen because the project target is low-compute feasibility:

- easier to run on a laptop
- easier to fine-tune than large models
- faster to test
- suitable for a student research/demo pipeline

---

## Why LoRA was used instead of full fine-tuning

### Full fine-tuning
In full fine-tuning, **all parameters of the base model** are updated during training.

If the base model has around **0.8 billion parameters**, then full fine-tuning would try to update that full set of learned weights.

That has major downsides:

- much higher memory usage
- much longer training time
- larger storage requirements
- harder to run on limited local hardware
- less practical for a lightweight project setup

### LoRA approach
To avoid that, this project uses **LoRA** (Low-Rank Adaptation), which is a form of **PEFT** (Parameter-Efficient Fine-Tuning).

Instead of updating the full model, LoRA:

- freezes the original pretrained weights
- adds small trainable adapter layers
- updates only those adapter parameters during training

This makes fine-tuning much lighter and more practical on limited hardware.

### LoRA config used

```python
peft_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)
```

### What these settings mean

#### `r=8`
The LoRA rank.  
This controls the size of the added adapter matrices.

Smaller rank:
- lighter training
- fewer trainable parameters

Larger rank:
- more adaptation capacity
- more compute/memory

---

#### `lora_alpha=16`
Scaling factor for the LoRA updates.

This controls how strongly the LoRA adapters influence the frozen base model.

---

#### `lora_dropout=0.05`
A small dropout used inside LoRA.

This helps regularization and can reduce overfitting.

---

#### `bias="none"`
Bias terms are not trained.

Only LoRA adapter weights are updated.

---

#### `task_type="CAUSAL_LM"`
This tells the library that the task is **causal language modeling**, meaning left-to-right text generation.

That matches chat-style response generation.

---

#### `target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]`
These are the attention projection layers targeted by LoRA.

They are important because they control how the model focuses on and relates information.

- `q_proj` = query projection
- `k_proj` = key projection
- `v_proj` = value projection
- `o_proj` = output projection

Instead of adapting the entire network, the project adapts these key attention-related layers across the transformer blocks.

### Main LoRA takeaway
Instead of fine-tuning the full model, the project fine-tuned only small adapter parameters attached to selected attention modules.

That made training much more feasible while still adapting the model toward Swisscom support behavior.

---

## Environment setup

Create and activate a virtual environment:

```bash
python -m venv qwen_env
source qwen_env/bin/activate
```

Install dependencies:

```bash
pip install --upgrade pip
pip install torch transformers accelerate datasets trl peft streamlit
```

### Notes
- On macOS, activation is:
  ```bash
  source qwen_env/bin/activate
  ```
- On lower-resource machines, training can be slow.
- Optional fast attention libraries were not installed in the local setup, so the model uses standard PyTorch execution.

---

## How the project was run locally

### Step 1: convert data
```bash
python convert_data.py
```

This creates:

- `train.jsonl`
- `test.jsonl`

from `data.json`.

---

### Step 2: run the base model
```bash
python chat_qwen.py
```

This lets you interact with the unfine-tuned base model and establish a baseline.

---

### Step 3: fine-tune the model
```bash
python finetune_qwen.py
```

This launches LoRA fine-tuning on the Swisscom training data.

---

### Step 4: run the fine-tuned model
```bash
python chat_finetuned.py
```

This loads the fine-tuned model artifacts and lets you chat with the adapted Swisscom assistant.

---

### Step 5: run the Streamlit UI
```bash
streamlit run app.py
```

This opens the Swisscom-styled chat interface in the browser.

---

## Current training configuration

The training pipeline was later moved to a notebook-based workflow for easier experimentation, but the fine-tuning logic is still the same.

The current full training configuration uses:

```python
training_args = SFTConfig(
    output_dir="./qwen_swisscom_lora",
    num_train_epochs=2,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    learning_rate=2e-4,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=200,
    save_steps=400,
    max_length=256,
    report_to="none",
    bf16=False,
    fp16=True,
)
```

### What these training settings mean

#### `output_dir="./qwen_swisscom_lora"`
Where checkpoints and saved training artifacts are written.

---

#### `num_train_epochs=2`
The model sees the full training dataset **4 times**.

More epochs mean stronger learning, but too many can risk overfitting.

---

#### `per_device_train_batch_size=1`
The model trains on one example at a time per device.

This is memory-safe, though slower than larger batches.

---

#### `per_device_eval_batch_size=1`
Evaluation is also done one example at a time.

---

#### `learning_rate=2e-4`
Controls how strongly trainable parameters are updated each step.

A higher learning rate trains faster but can be unstable.  
A lower learning rate is safer but slower.

---

#### `logging_steps=10`
Training logs are printed every 10 steps.

---

#### `eval_strategy="steps"`
Evaluation is run during training based on step intervals.

---

#### `eval_steps=200`
The model is evaluated every 200 training steps.

---

#### `save_steps=400`
A checkpoint is saved every 400 steps.

---

#### `max_length=256`
Each training example is limited to 256 tokens.

This was chosen to:

- reduce memory usage
- increase training speed
- keep the setup feasible on limited hardware

---

#### `bf16=False`
bfloat16 was disabled because it was not supported in the target setup.

---

#### `fp16=True`
Half precision is enabled to reduce memory use and speed up training on supported GPU hardware.

---

## Local training vs later notebook phase

The project originally focused on running and testing everything locally.

That local phase demonstrated:

- base model download and execution
- local chat testing
- local fine-tuning attempts
- local fine-tuned inference
- local Streamlit deployment

A later notebook/GPU phase was then used to push training further, but the local phase remains an important part of the experiment because it proved that the model and demo pipeline could run in a lightweight setting.

---

## Streamlit integration

The project now includes a Streamlit app for interactive chatting with the fine-tuned model.

### Streamlit features
- custom Swisscom-style red accent design
- local assistant chat UI
- support for a custom image/logo
- clear chat button
- max token slider
- cached model loading

### App behavior
The app loads:

- the base model
- the LoRA adapter from `qwen_swisscom_lora/final`
- the tokenizer
- and serves replies through a chat interface

### Run command
```bash
streamlit run app.py
```

---

## Observations from testing

### 1. Base model can run locally
The base model was successfully downloaded and run locally.

This showed that:
- local execution is feasible
- chat interaction works
- the model can be reused offline after the initial download

---

### 2. Fine-tuning pipeline works
After fixing LoRA target modules and device issues, the fine-tuning pipeline ran successfully and produced training logs.

This showed:
- data loading worked
- LoRA setup worked
- trainable parameters were updating
- the pipeline itself was functional

---

### 3. Fine-tuning improved domain style
The model became more Swisscom-like in tone and support style.

It often:
- stayed within Swisscom-related domains
- produced support-flavored answers
- behaved more like an assistant than the base model

---

### 4. Factual reliability remained limited
Even after retraining, the fine-tuned model still failed to faithfully reproduce many exact dataset answers.

Observed behavior included:
- partial correctness
- unsupported additions
- contradictions with training data
- hallucinated numbers or facts

This happened even for:
- some train questions
- some test questions
- some company fact questions

---

### 5. Procedural support questions were often better than company fact questions
The model tended to do somewhat better on operational support procedures, like reset steps, than on exact factual company-profile information such as employee count.

---

## Main conclusions

### Conclusion 1: fine-tuning improved style more than factual faithfulness
The model learned **how to answer like a Swisscom assistant** more than it learned to reproduce **exact Swisscom knowledge reliably**.

---

### Conclusion 2: lightweight LoRA fine-tuning is feasible
The project successfully demonstrated that a lightweight Qwen model can be fine-tuned on domain-specific data with LoRA and run locally in terminal and UI form.

---

### Conclusion 3: fine-tuning alone is not enough for dependable factual support
Even after retraining and increasing epochs, the model still hallucinated and contradicted some of the source answers.

That means fine-tuning alone is not sufficient for reliable factual customer support behavior.

---

### Conclusion 4: retrieval remains important
The broader project direction comparing fine-tuning and Graph RAG remains valid.

This experiment supports the idea that:

- **fine-tuning** helps tone, behavior, and domain style
- **retrieval / Graph RAG** helps factual grounding, traceability, and hallucination reduction

---

### Conclusion 5: best long-term system is likely hybrid
The strongest system would likely combine:

- a lightweight fine-tuned model for style and response behavior
- a structured knowledge base or Graph RAG layer for factual accuracy

---

## Suggested presentation summary

A concise explanation for presentation:

> We prepared a Swisscom Q&A dataset with 683 total examples, split it into 614 training and 69 test samples, converted it into chat-style JSONL, and fine-tuned a lightweight Qwen model using LoRA. We chose LoRA instead of full fine-tuning because full fine-tuning would require updating the full model, which is expensive in memory and computation, while LoRA adapts only selected attention-related layers. We trained the model with 4 epochs, batch size 1, learning rate 2e-4, and max length 256. The result was a fine-tuned Swisscom support assistant that can run in terminal scripts and a Streamlit UI. The model improved in support style and domain behavior, but factual faithfulness remained limited, which suggests that retrieval-based grounding is still necessary for reliable support answers.

---

## Short project takeaway

> Fine-tuning improved how the model answers, but not always what it answers.

---

## Common issues and fixes

### 1. `ModuleNotFoundError`
Install missing packages inside the active environment:

```bash
pip install torch transformers accelerate datasets trl peft streamlit
```

---

### 2. `Please specify target_modules`
Set LoRA target modules explicitly:

```python
target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
```

---

### 3. Device mismatch / MPS / meta errors
Avoid using `device_map="auto"` in the local fine-tuning setup.  
Load the model normally and move it to one device.

---

### 4. `set_page_config()` Streamlit error
Make sure:

```python
st.set_page_config(...)
```

is the first Streamlit command in `app.py`.

---

### 5. Fine-tuned model still hallucinates
This is not necessarily a code bug.  
It reflects the limitation of small-scale LoRA fine-tuning for factual recall.

Ways to improve:
- stricter system prompt
- more consistent data formatting
- stronger base model
- better evaluation
- retrieval grounding

---

## Commands

### Convert data
```bash
python convert_data.py
```

### Run base chat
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

### Run Streamlit app
```bash
streamlit run app.py
```

---

## Final summary

This repository demonstrates an end-to-end Swisscom support assistant pipeline:

1. prepare structured Swisscom Q&A data
2. convert it into chat-style fine-tuning examples
3. fine-tune a lightweight Qwen model with LoRA
4. save and reload the adapted model
5. test it through terminal chat
6. expose it through a Streamlit UI
7. analyze strengths and limitations

The most important outcome is that lightweight fine-tuning is feasible and useful for domain style adaptation, but exact factual reliability still benefits strongly from retrieval-based grounding.
