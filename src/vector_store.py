from datetime import datetime, timezone
from pathlib import Path
import hashlib
from typing import Any

from src.chunking import chunk_text
from src.config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
)
from src.embeddings import EmbeddingService
from src.models import ExtractedSegment, IngestionReport, SearchResult


def _metadata_value(value: Any) -> str | int | float | bool:
    if isinstance(value, (bool, int, float, str)):
        return value
    if value is None:
        return ""
    return str(value)


def _clean_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
    return {key: _metadata_value(value) for key, value in metadata.items()}


class VectorStore:
    def __init__(
        self,
        persist_dir: Path = CHROMA_DIR,
        collection_name: str = COLLECTION_NAME,
    ):
        import chromadb

        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_segments(
        self,
        segments: list[ExtractedSegment],
        embedder: EmbeddingService,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> IngestionReport:
        documents: list[str] = []
        metadatas: list[dict[str, str | int | float | bool]] = []
        ids: list[str] = []
        uploaded_at = datetime.now(timezone.utc).isoformat()

        for segment_index, segment in enumerate(segments, start=1):
            for chunk_index, chunk in enumerate(
                chunk_text(segment.text, chunk_size=chunk_size, overlap=chunk_overlap),
                start=1,
            ):
                content = str(chunk["text"])
                metadata = dict(segment.metadata)
                metadata["segment_index"] = segment_index
                metadata["chunk_index"] = chunk_index
                metadata["char_start"] = chunk["char_start"]
                metadata["char_end"] = chunk["char_end"]
                metadata["uploaded_at"] = uploaded_at

                raw_id = "|".join(
                    [
                        str(metadata.get("source_path", "")),
                        str(metadata.get("page_number", "")),
                        str(metadata.get("start_time", "")),
                        str(segment_index),
                        str(chunk_index),
                        content[:80],
                    ]
                )
                ids.append(hashlib.sha256(raw_id.encode("utf-8")).hexdigest())
                documents.append(content)
                metadatas.append(_clean_metadata(metadata))

        if not documents:
            source_name = segments[0].metadata.get("source_name", "unknown") if segments else "unknown"
            source_type = segments[0].metadata.get("source_type", "unknown") if segments else "unknown"
            return IngestionReport(
                source_name=str(source_name),
                source_type=str(source_type),
                segment_count=len(segments),
                chunk_count=0,
                message="No text chunks were created.",
            )

        embeddings = embedder.embed_texts(documents)
        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )

        first_metadata = segments[0].metadata
        return IngestionReport(
            source_name=str(first_metadata.get("source_name", "unknown")),
            source_type=str(first_metadata.get("source_type", "unknown")),
            segment_count=len(segments),
            chunk_count=len(documents),
            message=f"Stored {len(documents)} chunks from {len(segments)} extracted segments.",
        )

    def search(
        self,
        query: str,
        embedder: EmbeddingService,
        top_k: int,
    ) -> list[SearchResult]:
        if self.collection.count() == 0:
            return []

        query_embedding = embedder.embed_query(query)
        response = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        documents = response.get("documents", [[]])[0]
        metadatas = response.get("metadatas", [[]])[0]
        distances = response.get("distances", [[]])[0]

        results: list[SearchResult] = []
        for document, metadata, distance in zip(documents, metadatas, distances, strict=False):
            score = max(0.0, min(1.0, 1.0 - float(distance)))
            results.append(
                SearchResult(
                    content=document,
                    score=score,
                    metadata=dict(metadata or {}),
                )
            )
        return results

    def count(self) -> int:
        return int(self.collection.count())

    def reset(self) -> None:
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
