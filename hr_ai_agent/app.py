from __future__ import annotations

import os
import streamlit as st
from dotenv import load_dotenv

from rag_engine import HRRAGEngine

load_dotenv()

st.set_page_config(
    page_title="HR AI Agent | AI & ML Department",
    page_icon="🤝",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .hero {
        padding: 1.4rem 1.6rem;
        border-radius: 18px;
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 55%, #0f766e 100%);
        color: white;
        margin-bottom: 1.2rem;
    }
    .hero h1 { margin: 0 0 .35rem 0; font-size: 2.15rem; }
    .hero p { margin: 0; opacity: .88; font-size: 1rem; }
    .metric-card {
        border: 1px solid #e5e7eb; border-radius: 14px; padding: 1rem;
        background: white; min-height: 100px;
    }
    .metric-title { color: #64748b; font-size: .82rem; }
    .metric-value { font-size: 1.55rem; font-weight: 700; color: #0f172a; }
    .source-card {
        border-left: 4px solid #0f766e; padding: .65rem .8rem;
        background: #f8fafc; margin: .45rem 0; border-radius: 6px;
    }
    .small { color: #64748b; font-size: .82rem; }
    [data-testid="stSidebar"] { border-right: 1px solid #e5e7eb; }
</style>
""", unsafe_allow_html=True)


def get_engine() -> HRRAGEngine:
    if "engine" not in st.session_state:
        st.session_state.engine = HRRAGEngine(
            db_path=os.getenv("CHROMA_DB_PATH", "data/chroma_db"),
            collection_name=os.getenv("CHROMA_COLLECTION", "hr_policies"),
            chat_model=os.getenv("COHERE_CHAT_MODEL", "command-a-plus-05-2026"),
            embedding_model=os.getenv("COHERE_EMBED_MODEL", "embed-english-v3.0"),
        )
    return st.session_state.engine


def init_state():
    defaults = {
        "messages": [],
        "indexed_files": {},
        "top_k": 5,
        "last_index_info": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_sources(sources):
    if not sources:
        return
    with st.expander("📚 Policy sources used", expanded=False):
        for i, src in enumerate(sources, 1):
            st.markdown(
                f"""<div class="source-card">
                <b>{i}. {src['source']}</b>
                <span class="small"> · page {src.get('page', '?')} · chunk {src.get('chunk_index', '?')}</span>
                <br><span class="small">{src['preview']}</span>
                </div>""",
                unsafe_allow_html=True,
            )


def main():
    init_state()
    engine = get_engine()

    with st.sidebar:
        st.markdown("## 🤝 HR AI Agent")
        st.caption("AI & ML Department • Employee Policy Assistant")
        st.divider()

        st.subheader("Upload HR policies")
        uploaded_files = st.file_uploader(
            "PDF or DOCX files",
            type=["pdf", "docx"],
            accept_multiple_files=True,
            help="Upload employee handbook, leave policy, appraisal policy, attendance policy, code of conduct, etc.",
        )

        st.session_state.top_k = st.slider(
            "Retrieved policy sections",
            min_value=2,
            max_value=10,
            value=st.session_state.top_k,
        )

        col1, col2 = st.columns(2)
        with col1:
            index_clicked = st.button("Index", use_container_width=True, type="primary")
        with col2:
            clear_clicked = st.button("Clear", use_container_width=True)

        if clear_clicked:
            engine.reset()
            st.session_state.messages = []
            st.session_state.indexed_files = {}
            st.session_state.last_index_info = None
            st.rerun()

        if uploaded_files and index_clicked:
            with st.spinner("Reading policies, creating chunks and updating the HR knowledge base..."):
                try:
                    info = engine.ingest(uploaded_files, st.session_state.indexed_files)
                    st.session_state.indexed_files.update(info["indexed_hashes"])
                    st.session_state.last_index_info = info
                    st.success(
                        f"Indexed {len(info['added_files'])} file(s), "
                        f"{info['pages']} pages, {info['chunks']} chunks."
                    )
                    if info["skipped_files"]:
                        st.info("Already indexed: " + ", ".join(info["skipped_files"]))
                except Exception as exc:
                    st.error(f"Indexing failed: {exc}")

        st.divider()
        st.subheader("Knowledge base")
        if st.session_state.indexed_files:
            for name in st.session_state.indexed_files.values():
                st.write(f"📄 {name}")
            st.caption(f"{engine.count()} indexed policy chunks")
        else:
            st.info("No HR policies indexed yet.")

        st.divider()
        st.caption("Tip: Ask policy questions in natural language. Answers are grounded in the uploaded documents.")

    st.markdown("""
    <div class="hero">
      <h1>HR AI Agent</h1>
      <p>Ask questions about college HR policies and get concise, source-grounded answers for employees.</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    metrics = [
        ("Indexed documents", len(st.session_state.indexed_files)),
        ("Policy chunks", engine.count()),
        ("Retrieval depth", st.session_state.top_k),
        ("Mode", "Grounded RAG"),
    ]
    for col, (title, value) in zip((c1, c2, c3, c4), metrics):
        with col:
            st.markdown(
                f'<div class="metric-card"><div class="metric-title">{title}</div>'
                f'<div class="metric-value">{value}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("### 💬 Ask the HR Agent")
    if not st.session_state.messages:
        st.info(
            "Examples: **How many casual leave days are available?**  •  "
            "**What is the attendance policy?**  •  "
            "**What is the process for applying leave?**"
        )

    for message in st.session_state.messages:
        with st.chat_message(message["role"], avatar="🤖" if message["role"] == "assistant" else "👤"):
            st.markdown(message["text"])
            render_sources(message.get("sources", []))

    prompt = st.chat_input("Ask an HR policy question...")
    if prompt:
        if not st.session_state.indexed_files:
            st.warning("Please upload and index at least one HR policy document first.")
            return

        st.session_state.messages.append({"role": "user", "text": prompt})
        with st.chat_message("user", avatar="👤"):
            st.markdown(prompt)

        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Searching HR policies and preparing an answer..."):
                try:
                    answer, sources = engine.ask(prompt, st.session_state.top_k)
                    st.markdown(answer)
                    render_sources(sources)
                    st.session_state.messages.append(
                        {"role": "assistant", "text": answer, "sources": sources}
                    )
                except Exception as exc:
                    st.error(f"Assistant error: {exc}")


if __name__ == "__main__":
    main()
