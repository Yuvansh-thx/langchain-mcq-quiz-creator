import glob
import json
import os

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

from utils import build_llm, build_rag_index, extract_pdfs, generate_mcqs

load_dotenv()

LOCAL_MODELS = ["qwen2.5:1.5b", "llama3.2:1b"]
CLOUD_PRESETS = {
    "Groq (Free tier available)": {
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.1-8b-instant",
        "suggested_models": ["llama-3.1-8b-instant", "llama-3.3-70b-versatile"],
    },
    "OpenAI": {
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
        "suggested_models": ["gpt-4o-mini", "gpt-4o"],
    },
    "Google Gemini (OpenAI endpoint)": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "default_model": "gemini-2.0-flash",
        "suggested_models": ["gemini-2.0-flash", "gemini-2.5-flash"],
    },
    "Custom OpenAI-Compatible": {"base_url": "", "default_model": "", "suggested_models": []},
}


def get_setting(key: str, default: str = "") -> str:
    """Read a setting from environment variables first, then Streamlit secrets."""
    env_val = os.getenv(key)
    if env_val:
        return env_val
    try:
        secret_val = st.secrets.get(key)
        if secret_val:
            return str(secret_val)
    except Exception:
        pass
    return default


@st.cache_data(ttl=120, show_spinner=False)
def fetch_cloud_models(api_key: str, base_url: str) -> list[str]:
    client = OpenAI(api_key=api_key, base_url=base_url or None)
    return sorted(m.id for m in client.models.list().data if getattr(m, "id", None))


st.set_page_config(page_title="Quiz MCQ Creator", page_icon="📝", layout="wide")
st.title("📝 RAG Quiz MCQ Creator")
st.caption("Upload PDFs (or use the included sample docs), index them with FAISS + FastEmbed, and generate interactive quizzes.")

if "mcq_list" not in st.session_state:
    st.session_state.mcq_list = []
if "mcq_sources" not in st.session_state:
    st.session_state.mcq_sources = []
if "quiz_submitted" not in st.session_state:
    st.session_state.quiz_submitted = False

default_provider = get_setting("LLM_PROVIDER", "Ollama (Local / Remote)")
provider_options = ["Ollama (Local / Remote)", "Cloud API (OpenAI-Compatible)"]
provider_index = provider_options.index(default_provider) if default_provider in provider_options else 0

with st.sidebar:
    st.subheader("Model Settings")
    provider = st.radio("Provider", provider_options, index=provider_index)
    api_key = ""
    if provider == "Ollama (Local / Remote)":
        default_model = get_setting("OLLAMA_MODEL", "qwen2.5:1.5b")
        idx = LOCAL_MODELS.index(default_model) if default_model in LOCAL_MODELS else 0
        selected_model = st.selectbox("Ollama Model", LOCAL_MODELS, index=idx)
        custom_model = st.text_input("Or custom Ollama model", value="")
        model_name = custom_model.strip() or selected_model
        base_url = st.text_input("Ollama Base URL", value=get_setting("OLLAMA_BASE_URL", "http://localhost:11434"))
    else:
        preset_name = st.selectbox("Cloud Provider Preset", list(CLOUD_PRESETS.keys()))
        preset = CLOUD_PRESETS[preset_name]
        base_url = st.text_input(
            "API Base URL",
            value=get_setting("OPENAI_BASE_URL", "") or preset["base_url"],
            key=f"base_url_{preset_name}",
        )
        api_key = st.text_input("API Key", value=get_setting("OPENAI_API_KEY", ""), type="password")
        available_models = list(preset["suggested_models"])
        if api_key.strip():
            try:
                live = fetch_cloud_models(api_key.strip(), base_url.strip())
                if live:
                    available_models = live
            except Exception:
                pass
        default_cloud = get_setting("CLOUD_MODEL", "") or preset["default_model"]
        if available_models:
            idx = available_models.index(default_cloud) if default_cloud in available_models else 0
            selected_cloud = st.selectbox("Model", available_models, index=idx, key=f"sel_{preset_name}")
            custom_cloud = st.text_input("Or custom model ID", value="", key=f"cust_{preset_name}")
            model_name = custom_cloud.strip() or selected_cloud
        else:
            model_name = st.text_input("Model Name", value=default_cloud, key=f"mod_{preset_name}")

    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.1)

    st.divider()
    st.subheader("PDF Source")
    uploaded_pdfs = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
    sample_pdfs = sorted(glob.glob("docs/*.pdf"))
    use_sample = st.checkbox("Use built-in sample PDFs (docs/)", value=not bool(uploaded_pdfs))

with st.form("mcq_gen_form"):
    topic = st.text_input(
        "Quiz Topic / Query",
        value="Key concepts and economic facts from the documents",
        placeholder="e.g., India's economy, key definitions...",
    )
    c1, c2 = st.columns(2)
    num_questions = c1.slider("Number of Questions", 1, 10, 4)
    difficulty = c2.selectbox("Difficulty", ["Easy", "Medium", "Hard"], index=1)
    submit = st.form_submit_button("Generate Quiz", type="primary", use_container_width=True)

if submit:
    sources = uploaded_pdfs if uploaded_pdfs else (sample_pdfs if use_sample else [])
    if not sources:
        st.warning("Upload at least one PDF or select the built-in sample PDFs in the sidebar.")
    elif not topic.strip():
        st.warning("Please enter a quiz topic.")
    elif provider != "Ollama (Local / Remote)" and not api_key.strip():
        st.warning("Please enter an API key in the sidebar or Secrets.")
    else:
        try:
            with st.spinner("Reading PDFs, building FAISS index, and generating MCQs..."):
                docs = extract_pdfs(sources)
                vs = build_rag_index(docs)
                llm = build_llm(provider, model_name.strip(), temperature, base_url.strip(), api_key.strip())
                mcqs, rel_docs = generate_mcqs(vs, topic.strip(), int(num_questions), difficulty, llm)
                st.session_state.mcq_list = mcqs
                st.session_state.mcq_sources = rel_docs
                st.session_state.quiz_submitted = False
        except Exception as exc:
            st.error(f"MCQ generation failed: {exc}")

if st.session_state.mcq_list:
    st.subheader(f"Interactive Quiz ({len(st.session_state.mcq_list)} Questions)")
    with st.form("take_quiz_form"):
        user_answers = {}
        for idx, q in enumerate(st.session_state.mcq_list, start=1):
            st.markdown(f"**Q{idx}. {q.get('question', '')}**")
            opts = q.get("options", [])
            user_answers[idx] = st.radio(
                f"Select answer for Q{idx}",
                opts,
                index=None,
                key=f"quiz_q_{idx}",
                label_visibility="collapsed",
            )
        check_btn = st.form_submit_button("Check Score", type="primary")
        if check_btn:
            st.session_state.quiz_submitted = True

    if st.session_state.quiz_submitted:
        score = 0
        for idx, q in enumerate(st.session_state.mcq_list, start=1):
            chosen = user_answers.get(idx)
            correct = q.get("answer", "")
            if chosen == correct:
                score += 1
                st.success(f"Q{idx}: Correct! ({correct}) — {q.get('explanation', '')}")
            else:
                st.error(f"Q{idx}: Your answer: {chosen or 'None'} | Correct: {correct} — {q.get('explanation', '')}")
        st.info(f"Final Score: **{score} / {len(st.session_state.mcq_list)}**")

    st.download_button(
        "⬇️ Download Quiz JSON",
        data=json.dumps(st.session_state.mcq_list, indent=2),
        file_name="generated_quiz.json",
        mime="application/json",
    )

    if st.session_state.mcq_sources:
        with st.expander("Retrieved Document Chunks"):
            for d in st.session_state.mcq_sources:
                st.markdown(f"**Source:** `{d.metadata.get('source', 'Doc')}`")
                st.caption(d.page_content[:600])
