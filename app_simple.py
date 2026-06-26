from datetime import datetime
from pathlib import Path
import re
import uuid

import streamlit as st

from src.config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MIN_SCORE,
    DEFAULT_TOP_K,
    EMBEDDING_MODEL_NAME,
    OLLAMA_HOST,
    OLLAMA_MODEL,
    UPLOAD_DIR,
    WHISPER_MODEL_SIZE,
    ensure_directories,
)
from src.embeddings import EmbeddingService
from src.extractors import ExtractionError, extract_file, supported_extensions_for_streamlit
from src.rag_agent import RagAgent
from src.vector_store import VectorStore


st.set_page_config(
    page_title="SuperRAG",
    page_icon=None,
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; max-width: 1180px; }
    .mmrag-title { font-size: 2.4rem; font-weight: 750; margin-bottom: 0.2rem; }
    .mmrag-subtitle { color: #52606d; margin-bottom: 1.4rem; }
    div[data-testid="stMetric"] {
        background: #f7f9fb;
        border: 1px solid #e6eaf0;
        padding: 0.7rem 0.9rem;
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

ensure_directories()


@st.cache_resource(show_spinner=False)
def get_embedder() -> EmbeddingService:
    return EmbeddingService(model_name=EMBEDDING_MODEL_NAME)


@st.cache_resource(show_spinner=False)
def get_vector_store() -> VectorStore:
    return VectorStore(collection_name="mmrag_simple_demo")


def safe_file_name(file_name: str) -> str:
    stem = Path(file_name).stem
    suffix = Path(file_name).suffix.lower()
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("_") or "upload"
    timestamp = datetime.utcnow().strftime("%Y%m%d%H%M%S")
    return f"{timestamp}_{uuid.uuid4().hex[:8]}_{stem}{suffix}"


def save_upload(uploaded_file) -> Path:
    file_path = UPLOAD_DIR / safe_file_name(uploaded_file.name)
    file_path.write_bytes(uploaded_file.getbuffer())
    return file_path


def evidence_label(metadata: dict) -> str:
    label = str(metadata.get("source_name", "Unknown source"))
    source_type = str(metadata.get("source_type", "source"))
    page = metadata.get("page_number")
    start_time = metadata.get("start_time")

    if page:
        return f"{label} - {source_type}, page {page}"
    if start_time not in (None, ""):
        return f"{label} - {source_type}, {start_time}s"
    return f"{label} - {source_type}"


embedder = get_embedder()
store = get_vector_store()

st.markdown('<div class="mmrag-title">SuperRAG</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="mmrag-subtitle">Upload files, ask a question, and get a source-backed answer.</div>',
    unsafe_allow_html=True,
)

top_left, top_right = st.columns([2, 1])
with top_left:
    st.metric("Knowledge base entries", store.count())
with top_right:
    if st.button("Clear knowledge base", use_container_width=True):
        store.reset()
        st.cache_resource.clear()
        st.rerun()

upload_col, ask_col = st.columns([1, 1.35], gap="large")

with upload_col:
    st.subheader("Add Sources")
    uploaded_files = st.file_uploader(
        "Upload PDF, image, audio, or video files",
        type=supported_extensions_for_streamlit(),
        accept_multiple_files=True,
    )

    if st.button("Process Uploads", type="primary", use_container_width=True, disabled=not uploaded_files):
        for uploaded_file in uploaded_files or []:
            with st.status(f"Processing {uploaded_file.name}", expanded=False) as status:
                try:
                    saved_path = save_upload(uploaded_file)
                    segments = extract_file(
                        saved_path,
                        original_name=uploaded_file.name,
                        whisper_model_size=WHISPER_MODEL_SIZE,
                    )
                    report = store.add_segments(
                        segments,
                        embedder=embedder,
                        chunk_size=DEFAULT_CHUNK_SIZE,
                        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
                    )
                    status.update(label=report.message, state="complete")
                except ExtractionError as exc:
                    status.update(label=str(exc), state="error")
                except Exception as exc:
                    status.update(label=f"Unexpected error: {exc}", state="error")

with ask_col:
    st.subheader("Ask SuperRAG")
    question = st.text_area(
        "Question",
        placeholder="Example: Summarize the uploaded document.",
        height=120,
    )

    if st.button("Get Answer", type="primary", use_container_width=True, disabled=not question.strip()):
        agent = RagAgent(
            vector_store=store,
            embedder=embedder,
            ollama_host=OLLAMA_HOST,
            ollama_model=OLLAMA_MODEL,
        )

        with st.spinner("Searching sources and preparing answer..."):
            response = agent.answer(
                query=question.strip(),
                top_k=DEFAULT_TOP_K,
                min_score=DEFAULT_MIN_SCORE,
                allow_web_fallback=False,
            )

        st.markdown("### Answer")
        st.write(response.answer)

        status_cols = st.columns(3)
        status_cols[0].metric("Source", response.origin)
        status_cols[1].metric("Evidence found", "Yes" if response.sufficient else "No")
        status_cols[2].metric("LLM", "Used" if response.llm_used else "Not used")

        if response.retrieval_quality.get("llm_error"):
            st.warning(response.retrieval_quality["llm_error"])

        st.markdown("### Evidence")
        if not response.evidence:
            st.info("No matching evidence was found.")
        for index, item in enumerate(response.evidence, start=1):
            with st.expander(f"Evidence {index}: {evidence_label(item.metadata)}"):
                st.write(item.content)
