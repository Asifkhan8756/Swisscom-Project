import base64
from pathlib import Path

import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

st.set_page_config(
    page_title="Swisscom Fine-Tuned Chat",
    page_icon="🔴",
    layout="wide",
)

LOGO_PATH = "./swisscom-podcast.png"

SWISSCOM_RED = "#E20000"
SWISSCOM_BLUE = "#0062E2"

MODEL_OPTIONS = {
    "Apertus Fine-Tuned": {
        "base_model": "swiss-ai/Apertus-8B-Instruct-2509",
        "adapter_path": "./apertus-swisscom-lora",
        "label": "Fine-tuned Apertus 8B assistant for Swisscom-related Q&A.",
        "quantize": True,  # 8B needs 4-bit quantization
    },
    "Qwen Fine-Tuned": {
        "base_model": "Qwen/Qwen3.5-0.8B",
        "adapter_path": "./qwen_swisscom_lora/final",
        "label": "Fine-tuned Qwen assistant for Swisscom-related Q&A.",
        "quantize": False,  # 0.8B fits in fp16
    },
}


def image_to_base64(image_path: str) -> str:
    path = Path(image_path)
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode()


logo_base64 = image_to_base64(LOGO_PATH)

watermark_css = ""
if logo_base64:
    watermark_css = f"""
    .stApp::before {{
        content: "";
        position: fixed;
        inset: 0;
        background-image: url("data:image/png;base64,{logo_base64}");
        background-repeat: no-repeat;
        background-position: center center;
        background-size: 480px;
        opacity: 0.045;
        pointer-events: none;
        z-index: 0;
        filter: grayscale(10%);
    }}
    """

st.markdown(
    f"""
    <style>
        .stApp {{
            background:
                radial-gradient(circle at top right, rgba(0, 98, 226, 0.06), transparent 25%),
                linear-gradient(180deg, #f8fbff 0%, #f4f7fb 100%);
        }}

        {watermark_css}

        .block-container {{
            position: relative;
            z-index: 1;
            padding-top: 2rem;
        }}

        .main-title {{
            font-size: 2.2rem;
            font-weight: 800;
            color: {SWISSCOM_RED};
            margin-bottom: 0.15rem;
        }}

        .sub-title {{
            color: #4b5563;
            font-size: 1rem;
            margin-bottom: 1.2rem;
        }}

        .top-banner {{
            background: linear-gradient(90deg, {SWISSCOM_BLUE} 0%, #ff4b5c 100%);
            padding: 1rem 1.2rem;
            border-radius: 18px;
            color: white;
            font-weight: 700;
            margin-bottom: 1rem;
            margin-top: 1rem;
            box-shadow: 0 8px 24px rgba(0, 98, 226, 0.18);
        }}

        .swisscom-badge {{
            display: inline-block;
            background-color: white;
            color: {SWISSCOM_BLUE};
            font-weight: 800;
            border-radius: 10px;
            padding: 0.15rem 0.5rem;
            margin-left: 0.4rem;
        }}

        .small-note {{
            font-size: 0.9rem;
            color: #666;
        }}

        section[data-testid="stSidebar"] {{
            background: rgba(255, 255, 255, 0.92);
            border-right: 1px solid #e5e7eb;
            backdrop-filter: blur(8px);
        }}

        .sidebar-card {{
            background: linear-gradient(180deg, #ffffff 0%, #f5f9ff 100%);
            border: 1px solid #d7e8ff;
            border-radius: 16px;
            padding: 0.95rem;
            margin-bottom: 1rem;
            box-shadow: 0 6px 16px rgba(0, 98, 226, 0.08);
        }}

        .chat-tip {{
            background: rgba(255, 255, 255, 0.9);
            border-left: 4px solid {SWISSCOM_BLUE};
            padding: 0.8rem 0.9rem;
            border-radius: 12px;
            color: #333;
            margin-bottom: 0.8rem;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.04);
        }}

        [data-testid="stChatMessage"] {{
            background: rgba(255, 255, 255, 0.82);
            border: 1px solid rgba(214, 224, 235, 0.95);
            border-radius: 18px;
            padding: 0.45rem 0.7rem;
            margin-bottom: 0.7rem;
            box-shadow: 0 8px 20px rgba(15, 23, 42, 0.06);
            backdrop-filter: blur(6px);
        }}

        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]),
        [data-testid="stChatMessage"]:has(img[alt="assistant avatar"]) {{
            background: rgba(234, 243, 255, 0.88);
            border: 1px solid rgba(180, 212, 255, 0.95);
        }}

        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {{
            background: rgba(255, 255, 255, 0.9);
        }}

        .stChatInputContainer {{
            background: rgba(255, 255, 255, 0.88);
            border-top: 1px solid #e5e7eb;
            backdrop-filter: blur(8px);
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


def get_device():
    return "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


@st.cache_resource(show_spinner=False)
def load_selected_model(model_key: str):
    config = MODEL_OPTIONS[model_key]
    device = get_device()

    tokenizer = AutoTokenizer.from_pretrained(config["adapter_path"], trust_remote_code=True)

    # 8B models need 4-bit quantization to fit in GPU memory
    if config["quantize"] and torch.cuda.is_available():
        base_model = AutoModelForCausalLM.from_pretrained(
            config["base_model"],
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            ),
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            config["base_model"],
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            trust_remote_code=True,
        )

    model = PeftModel.from_pretrained(base_model, config["adapter_path"])

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id

    # only manually move to device if not using quantization (device_map="auto" handles it)
    if not config["quantize"]:
        model.to(device)

    model.eval()

    return tokenizer, model, device, config


SYSTEM_PROMPT = (
    "You are a Swisscom support assistant. "
    "Give only one final answer to the user. "
    "Do not repeat items, do not continue the conversation by yourself, "
    "and do not include role labels, internal reasoning, think tags, code blocks, or LaTeX. "
    "Answer clearly, briefly, and accurately. "
    "If unsure, say you do not know."
)


def is_greeting(text: str) -> bool:
    text = text.strip().lower()
    return text in {
        "hi", "hello", "hey", "hii", "hey there",
        "good morning", "good afternoon", "good evening"
    }


def clean_answer(answer: str) -> str:
    # Remove Apertus thinking/deliberation artifacts
    answer = answer.replace("<think>", "").replace("</think>", "").strip()

    stop_markers = [
        "Deliberation:",
        "Tool Capabilities:",
        "\nuser",
        "\nassistant",
        "\nUser",
        "\nAssistant",
        " user ",
        " assistant ",
        "User:",
        "Assistant:",
        "\\begin{",
        "\\boxed{",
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


def reset_chat():
    st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    st.session_state.chat_history = []


with st.sidebar:
    if Path(LOGO_PATH).exists():
        st.image(LOGO_PATH, width=120)

    selected_model = st.radio(
        "Choose model",
        list(MODEL_OPTIONS.keys()),
        index=0,
    )

    tokenizer, model, device, selected_config = load_selected_model(selected_model)

    st.markdown(
        f"""
        <div class="sidebar-card">
            <h3 style="margin-top:0; color:{SWISSCOM_BLUE};">{selected_model}</h3>
            <p style="margin-bottom:0.4rem;">
                {selected_config["label"]}
            </p>
            <p class="small-note" style="margin-bottom:0;">
                Base model: {selected_config["base_model"]}<br>
                Device: {device}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    max_new_tokens = st.slider("Max reply tokens", 40, 200, 100, 10)

    st.markdown(
        """
        <div class="chat-tip">
            Try asking about internet, mobile, router setup, SIM activation, roaming, or support procedures.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Clear chat"):
        reset_chat()
        st.rerun()

if "active_model" not in st.session_state:
    st.session_state.active_model = selected_model
    reset_chat()

if st.session_state.active_model != selected_model:
    st.session_state.active_model = selected_model
    reset_chat()

col1, col2 = st.columns([1, 8])
with col1:
    if Path(LOGO_PATH).exists():
        st.image(LOGO_PATH, width=70)
with col2:
    st.markdown(
        f"""
        <div class="top-banner">
            Swisscom Fine-Tuned Support Chat
            <span class="swisscom-badge">{selected_model}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown('<div class="main-title">Swisscom Assistant</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Compare fine-tuned Qwen and Apertus in one Streamlit UI.</div>',
    unsafe_allow_html=True,
)

USER_AVATAR = "👤"
ASSISTANT_AVATAR = LOGO_PATH if Path(LOGO_PATH).exists() else "🤖"

for msg in st.session_state.chat_history:
    avatar = USER_AVATAR if msg["role"] == "user" else ASSISTANT_AVATAR
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])


def generate_reply(history, max_tokens=100):
    text = tokenizer.apply_chat_template(
        history,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer([text], return_tensors="pt", add_special_tokens=False).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            do_sample=True,
            temperature=0.8,
            top_p=0.9,
            repetition_penalty=1.15,
            no_repeat_ngram_size=4,
        )

    new_tokens = outputs[0][len(inputs.input_ids[0]):]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
    answer = clean_answer(answer)

    if not answer:
        answer = "I'm not sure about that. Could you rephrase your question?"

    return answer


user_input = st.chat_input("Ask a Swisscom question...")

if user_input:
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(user_input)

    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        with st.spinner("Thinking..."):
            if is_greeting(user_input):
                answer = "Hello! How can I help you with Swisscom services today?"
            else:
                answer = generate_reply(st.session_state.messages, max_tokens=max_new_tokens)
            st.markdown(answer)

    st.session_state.chat_history.append({"role": "assistant", "content": answer})
    st.session_state.messages.append({"role": "assistant", "content": answer})