from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ExtractedSegment:
    text: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class IngestionReport:
    source_name: str
    source_type: str
    segment_count: int
    chunk_count: int
    message: str


@dataclass(frozen=True)
class SearchResult:
    content: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AgentResponse:
    answer: str
    origin: str
    sufficient: bool
    evidence: list[SearchResult]
    retrieval_quality: dict[str, Any]
    llm_used: bool
    fallback_used: bool = False
