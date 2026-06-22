from dataclasses import dataclass

from src.config import DEFAULT_MIN_SCORE, DEFAULT_TOP_K, OLLAMA_HOST, OLLAMA_MODEL
from src.embeddings import EmbeddingService
from src.llm import (
    LLMError,
    OllamaClient,
    build_grounded_prompt,
    extractive_fallback_answer,
)
from src.models import AgentResponse, SearchResult
from src.vector_store import VectorStore
from src.web_search import WebSearchError, search_web


@dataclass
class RetrievalAssessment:
    sufficient: bool
    top_score: float
    average_score: float
    result_count: int
    reason: str


def assess_retrieval(
    results: list[SearchResult],
    min_score: float = DEFAULT_MIN_SCORE,
) -> RetrievalAssessment:
    if not results:
        return RetrievalAssessment(
            sufficient=False,
            top_score=0.0,
            average_score=0.0,
            result_count=0,
            reason="No local knowledge base results were found.",
        )

    scores = [result.score for result in results]
    top_score = max(scores)
    average_score = sum(scores[:3]) / min(len(scores), 3)
    sufficient = top_score >= min_score
    reason = (
        f"Top similarity score {top_score:.3f} meets threshold {min_score:.3f}."
        if sufficient
        else f"Top similarity score {top_score:.3f} is below threshold {min_score:.3f}."
    )

    return RetrievalAssessment(
        sufficient=sufficient,
        top_score=top_score,
        average_score=average_score,
        result_count=len(results),
        reason=reason,
    )


class RagAgent:
    def __init__(
        self,
        vector_store: VectorStore,
        embedder: EmbeddingService,
        ollama_host: str = OLLAMA_HOST,
        ollama_model: str = OLLAMA_MODEL,
    ):
        self.vector_store = vector_store
        self.embedder = embedder
        self.ollama = OllamaClient(host=ollama_host, model=ollama_model)

    def answer(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = DEFAULT_MIN_SCORE,
        allow_web_fallback: bool = False,
    ) -> AgentResponse:
        local_results = self.vector_store.search(query, self.embedder, top_k=top_k)
        assessment = assess_retrieval(local_results, min_score=min_score)
        retrieval_quality = {
            "top_score": assessment.top_score,
            "average_score": assessment.average_score,
            "result_count": assessment.result_count,
            "reason": assessment.reason,
        }

        if assessment.sufficient:
            return self._generate_response(
                query=query,
                results=local_results,
                origin="Local Knowledge Base only",
                sufficient=True,
                retrieval_quality=retrieval_quality,
            )

        if allow_web_fallback:
            try:
                web_results = search_web(query, max_results=top_k)
            except WebSearchError as exc:
                retrieval_quality["web_fallback_error"] = str(exc)
                return self._insufficient_response(local_results, retrieval_quality)

            if web_results:
                return self._generate_response(
                    query=query,
                    results=web_results,
                    origin="Web Search Fallback",
                    sufficient=True,
                    retrieval_quality=retrieval_quality,
                    fallback_used=True,
                )

        return self._insufficient_response(local_results, retrieval_quality)

    def _generate_response(
        self,
        query: str,
        results: list[SearchResult],
        origin: str,
        sufficient: bool,
        retrieval_quality: dict[str, float | int | str],
        fallback_used: bool = False,
    ) -> AgentResponse:
        prompt = build_grounded_prompt(query, results, origin)
        try:
            answer = self.ollama.generate(prompt)
            llm_used = True
        except LLMError as exc:
            answer = extractive_fallback_answer(query, results, origin)
            retrieval_quality["llm_error"] = str(exc)
            llm_used = False

        return AgentResponse(
            answer=answer,
            origin=origin,
            sufficient=sufficient,
            evidence=results,
            retrieval_quality=retrieval_quality,
            llm_used=llm_used,
            fallback_used=fallback_used,
        )

    def _insufficient_response(
        self,
        local_results: list[SearchResult],
        retrieval_quality: dict[str, float | int | str],
    ) -> AgentResponse:
        return AgentResponse(
            answer=(
                "No sufficient information was found in the local knowledge base "
                "to answer this question."
            ),
            origin="Local Knowledge Base only",
            sufficient=False,
            evidence=local_results[:3],
            retrieval_quality=retrieval_quality,
            llm_used=False,
            fallback_used=False,
        )
