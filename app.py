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
    page_title="MMRAG",
    page_icon=None,
    layout="wide",
)

ensure_directories()


@st.cache_resource(show_spinner=False)
def get_embedder(model_name: str) -> EmbeddingService:
    return EmbeddingService(model_name=model_name)


@st.cache_resource(show_spinner=False)
def get_vector_store() -> VectorStore:
    return VectorStore()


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


def render_evidence(evidence):
    for index, item in enumerate(evidence, start=1):
        metadata = item.metadata
        label = metadata.get("source_name", metadata.get("url", "Unknown source"))
        source_type = metadata.get("source_type", "unknown")
        details = [f"type: {source_type}", f"score: {item.score:.3f}"]
        if metadata.get("page_number"):
            details.append(f"page: {metadata['page_number']}")
        if metadata.get("start_time") not in (None, ""):
            details.append(f"time: {metadata.get('start_time')}s-{metadata.get('end_time')}s")
        if metadata.get("url"):
            details.append(f"url: {metadata['url']}")

        with st.expander(f"E{index}: {label}"):
            st.caption(" | ".join(details))
            st.write(item.content)


store = get_vector_store()

st.title("MMRAG")

with st.sidebar:
    st.header("Runtime")
    embedding_model = st.text_input(
        "Embedding model",
        value="sentence-transformers/all-MiniLM-L6-v2",
    )
    ollama_host = st.text_input("Ollama host", value=OLLAMA_HOST)
    ollama_model = st.text_input("Ollama model", value=OLLAMA_MODEL)
    whisper_model_size = st.selectbox(
        "Whisper model",
        ["tiny", "base", "small", "medium", "large-v3"],
        index=["tiny", "base", "small", "medium", "large-v3"].index(WHISPER_MODEL_SIZE)
        if WHISPER_MODEL_SIZE in ["tiny", "base", "small", "medium", "large-v3"]
        else 1,
    )
    chunk_size = st.slider("Chunk size", 300, 2000, DEFAULT_CHUNK_SIZE, 100)
    chunk_overlap = st.slider("Chunk overlap", 0, 400, DEFAULT_CHUNK_OVERLAP, 20)

embedder = get_embedder(embedding_model)

ingest_tab, ask_tab, kb_tab = st.tabs(["Ingest", "Ask", "Knowledge Base"])

with ingest_tab:
    st.subheader("Upload sources")
    uploaded_files = st.file_uploader(
        "PDFs, images, audio, and video",
        type=supported_extensions_for_streamlit(),
        accept_multiple_files=True,
    )

    if st.button("Ingest files", type="primary", disabled=not uploaded_files):
        for uploaded_file in uploaded_files or []:
            with st.status(f"Processing {uploaded_file.name}", expanded=False) as status:
                try:
                    saved_path = save_upload(uploaded_file)
                    segments = extract_file(
                        saved_path,
                        original_name=uploaded_file.name,
                        whisper_model_size=whisper_model_size,
                    )
                    report = store.add_segments(
                        segments,
                        embedder=embedder,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    )
                    status.update(
                        label=f"{report.source_name}: {report.message}",
                        state="complete",
                    )
                except ExtractionError as exc:
                    status.update(label=f"{uploaded_file.name}: {exc}", state="error")
                except Exception as exc:
                    status.update(
                        label=f"{uploaded_file.name}: unexpected error: {exc}",
                        state="error",
                    )

with ask_tab:
    st.subheader("Ask the agent")
    query = st.text_area("Question", height=110)
    col_a, col_b, col_c = st.columns([1, 1, 1])
    with col_a:
        top_k = st.slider("Retrieved chunks", 1, 12, DEFAULT_TOP_K)
    with col_b:
        min_score = st.slider("Sufficiency threshold", 0.05, 0.80, DEFAULT_MIN_SCORE, 0.05)
    with col_c:
        allow_web_fallback = st.checkbox("Allow internet search", value=False)

    if st.button("Run query", type="primary", disabled=not query.strip()):
        agent = RagAgent(
            vector_store=store,
            embedder=embedder,
            ollama_host=ollama_host,
            ollama_model=ollama_model,
        )
        with st.spinner("Retrieving and generating answer..."):
            response = agent.answer(
                query=query.strip(),
                top_k=top_k,
                min_score=min_score,
                allow_web_fallback=allow_web_fallback,
            )

        st.markdown("#### Answer")
        st.write(response.answer)

        metric_cols = st.columns(4)
        metric_cols[0].metric("Origin", response.origin)
        metric_cols[1].metric("Sufficient", "Yes" if response.sufficient else "No")
        metric_cols[2].metric(
            "Top score",
            f"{response.retrieval_quality.get('top_score', 0.0):.3f}",
        )
        metric_cols[3].metric("LLM used", "Yes" if response.llm_used else "No")

        st.caption(response.retrieval_quality.get("reason", ""))
        if response.retrieval_quality.get("agent_steps"):
            st.caption(f"Agent workflow: {response.retrieval_quality['agent_steps']}")
        if response.retrieval_quality.get("llm_error"):
            st.warning(response.retrieval_quality["llm_error"])
        if response.retrieval_quality.get("web_fallback_error"):
            st.warning(response.retrieval_quality["web_fallback_error"])

        st.markdown("#### Evidence")
        if response.evidence:
            render_evidence(response.evidence)
        else:
            st.info("No evidence retrieved.")

with kb_tab:
    st.subheader("Knowledge base")
    st.metric("Stored chunks", store.count())
    st.write(f"Uploads directory: `{UPLOAD_DIR}`")

    if st.button("Reset knowledge base"):
        store.reset()
        st.cache_resource.clear()
        st.rerun()
