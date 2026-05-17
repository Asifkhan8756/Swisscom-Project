import base64
from pathlib import Path

import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

st.set_page_config(
    page_title="Swisscom Fine-Tuned Chat",
    page_icon="🔴",
    layout="wide",
)

BASE_MODEL = "Qwen/Qwen3.5-0.8B"
ADAPTER_PATH = "./qwen_swisscom_lora/final"
LOGO_PATH = "./swisscom-podcast.png"

SWISSCOM_RED = "#E20000"
SWISSCOM_BLUE = "#0062E2"
SWISSCOM_LIGHT = "#EAF3FF"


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


@st.cache_resource
def load_model():
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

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

    return tokenizer, model, device


tokenizer, model, device = load_model()

SYSTEM_PROMPT = (
    "You are a Swisscom support assistant. "
    "Give only one final answer to the user. "
    "Do not repeat items, do not continue the conversation by yourself, "
    "and do not include role labels, internal reasoning, or think tags. "
    "Answer clearly, briefly, and accurately. "
    "If unsure, say you do not know."
)

with st.sidebar:
    st.image(LOGO_PATH, width=120)

    st.markdown(
        f"""
        <div class="sidebar-card">
            <h3 style="margin-top:0; color:{SWISSCOM_BLUE};">Swisscom FT Chat</h3>
            <p style="margin-bottom:0.4rem;">
                Fine-tuned Qwen assistant for Swisscom-related Q&A.
            </p>
            <p class="small-note" style="margin-bottom:0;">
                Base model: {BASE_MODEL}<br>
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
        st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        st.session_state.chat_history = []
        st.rerun()

col1, col2 = st.columns([1, 8])
with col1:
    st.image(LOGO_PATH, width=70)
with col2:
    st.markdown(
        f"""
        <div class="top-banner">
            Swisscom Fine-Tuned Support Chat
            <span class="swisscom-badge">Local Demo</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown('<div class="main-title">Swisscom Assistant</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">A Streamlit chat UI for your fine-tuned local Swisscom support model.</div>',
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


def clean_answer(answer: str) -> str:
    answer = answer.replace("<think>", "").replace("</think>", "").strip()

    stop_markers = [
        "\nuser",
        "\nassistant",
        "\nUser",
        "\nAssistant",
        " user ",
        " assistant ",
        "User:",
        "Assistant:",
    ]
    for marker in stop_markers:
        if marker in answer:
            answer = answer.split(marker)[0].strip()

    while "\n\n\n" in answer:
        answer = answer.replace("\n\n\n", "\n\n")

    return answer.strip()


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
            repetition_penalty=1.15,
            no_repeat_ngram_size=4,
        )

    new_tokens = outputs[0][len(inputs.input_ids[0]):]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    answer = answer.replace("<think>", "").replace("</think>", "").strip()

    stop_markers = [
        "\nuser", "\nassistant", "\nUser", "\nAssistant",
        " user ", " assistant ", "User:", "Assistant:"
    ]
    for marker in stop_markers:
        if marker in answer:
            answer = answer.split(marker)[0].strip()

    # extra cleanup for repeated bullet/list tails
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
    answer = "\n".join(cleaned_lines).strip()

    return answer


USER_AVATAR = "👤"
ASSISTANT_AVATAR = LOGO_PATH

for msg in st.session_state.chat_history:
    avatar = USER_AVATAR if msg["role"] == "user" else ASSISTANT_AVATAR
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

user_input = st.chat_input("Ask a Swisscom question...")

if user_input:
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(user_input)

    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        with st.spinner("Thinking..."):
            answer = generate_reply(st.session_state.messages, max_tokens=max_new_tokens)
            st.markdown(answer)

    st.session_state.chat_history.append({"role": "assistant", "content": answer})
    st.session_state.messages.append({"role": "assistant", "content": answer})