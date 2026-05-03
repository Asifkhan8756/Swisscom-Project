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

SWISSCOM_RED = "#0062E2"

st.markdown(
    f"""
    <style>
        .stApp {{
            background-color: #f7f7f8;
        }}

        .main-title {{
            font-size: 2.2rem;
            font-weight: 800;
            color: {SWISSCOM_RED};
            margin-bottom: 0.15rem;
        }}

        .sub-title {{
            color: #444;
            font-size: 1rem;
            margin-bottom: 1.2rem;
        }}

        .top-banner {{
            background: linear-gradient(90deg, {SWISSCOM_RED} 0%, #ff4b5c 100%);
            padding: 1rem 1.2rem;
            border-radius: 16px;
            color: white;
            font-weight: 700;
            margin-bottom: 1rem;
            box-shadow: 0 6px 18px rgba(226, 0, 26, 0.18);
        }}

        .swisscom-badge {{
            display: inline-block;
            background-color: white;
            color: {SWISSCOM_RED};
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
            background: #ffffff;
            border-right: 1px solid #ececec;
        }}

        .sidebar-card {{
            background: #fff5f6;
            border: 1px solid #ffd6db;
            border-radius: 14px;
            padding: 0.9rem;
            margin-bottom: 1rem;
        }}

        .chat-tip {{
            background: #ffffff;
            border-left: 4px solid {SWISSCOM_RED};
            padding: 0.75rem 0.9rem;
            border-radius: 10px;
            color: #333;
            margin-bottom: 0.8rem;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH)

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float32,
    )

    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)

    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id

    model.to(device)
    model.eval()

    return tokenizer, model, device


tokenizer, model, device = load_model()

with st.sidebar:
    st.image(LOGO_PATH, width=120)

    st.markdown(
        f"""
        <div class="sidebar-card">
            <h3 style="margin-top:0; color:{SWISSCOM_RED};">Swisscom FT Chat</h3>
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

    max_new_tokens = st.slider("Max reply tokens", 50, 300, 180, 10)

    st.markdown(
        """
        <div class="chat-tip">
            Try asking about internet, mobile, router setup, SIM activation, roaming, or support procedures.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Clear chat"):
        st.session_state.messages = [
            {
                "role": "system",
                "content": (
                    "You are a Swisscom support assistant. "
                    "Answer clearly, briefly, and accurately. "
                    "If unsure, say you do not know."
                ),
            }
        ]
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
    st.session_state.messages = [
        {
            "role": "system",
            "content": (
                "You are a Swisscom support assistant. "
                "Answer clearly, briefly, and accurately. "
                "If unsure, say you do not know."
            ),
        }
    ]

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


def generate_reply(history, max_tokens=180):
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
            do_sample=False,
        )

    new_tokens = outputs[0][len(inputs.input_ids[0]):]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return answer.strip()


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