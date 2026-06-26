import textwrap
from typing import Iterable

import requests

from src.config import OLLAMA_HOST, OLLAMA_MODEL
from src.models import SearchResult


class LLMError(RuntimeError):
    pass


class OllamaClient:
    def __init__(
        self,
        host: str = OLLAMA_HOST,
        model: str = OLLAMA_MODEL,
        timeout: int = 120,
    ):
        self.host = host.rstrip("/")
        self.model = model
        self.timeout = timeout

    def generate(self, prompt: str) -> str:
        try:
            response = requests.post(
                f"{self.host}/api/generate",
                json={"model": self.model, "prompt": prompt, "stream": False},
                timeout=self.timeout,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise LLMError(
                f"Could not reach Ollama at {self.host}. Start Ollama or update OLLAMA_HOST."
            ) from exc

        payload = response.json()
        answer = str(payload.get("response", "")).strip()
        if not answer:
            raise LLMError("Ollama returned an empty answer.")
        return answer


def format_evidence(results: Iterable[SearchResult]) -> str:
    context_blocks: list[str] = []
    for index, result in enumerate(results, start=1):
        metadata = result.metadata
        source_name = metadata.get("source_name", metadata.get("title", "unknown"))
        source_type = metadata.get("source_type", "unknown")
        locator_parts = []
        if metadata.get("page_number"):
            locator_parts.append(f"page {metadata['page_number']}")
        if metadata.get("start_time") not in (None, ""):
            locator_parts.append(f"{metadata.get('start_time')}s-{metadata.get('end_time')}s")
        if metadata.get("url"):
            locator_parts.append(str(metadata["url"]))

        locator = f" ({', '.join(locator_parts)})" if locator_parts else ""
        context_blocks.append(
            textwrap.dedent(
                f"""
                [E{index}] {source_type}: {source_name}{locator}
                Score: {result.score:.3f}
                Content: {result.content}
                """
            ).strip()
        )
    return "\n\n".join(context_blocks)


def build_grounded_prompt(query: str, results: list[SearchResult], origin: str) -> str:
    evidence = format_evidence(results)
    return textwrap.dedent(
        f"""
        You are an agentic retrieval QA assistant.
        Source origin: {origin}.
        Answer the user using only the provided evidence.
        If the evidence does not support an answer, say that the available evidence is insufficient.
        Cite evidence inline using labels like [E1] or [E2].
        At the end, include a short line: Source origin: {origin}.

        User question:
        {query}

        Evidence:
        {evidence}

        Final answer:
        """
    ).strip()


def extractive_fallback_answer(query: str, results: list[SearchResult], origin: str) -> str:
    if not results:
        return "No sufficient information was found to answer this question."

    top_snippets = []
    for index, result in enumerate(results[:3], start=1):
        snippet = result.content.strip().replace("\n", " ")
        if len(snippet) > 650:
            snippet = snippet[:647].rstrip() + "..."
        top_snippets.append(f"[E{index}] {snippet}")

    joined = "\n\n".join(top_snippets)
    return (
        "The local LLM was unavailable, so this is an extractive answer from "
        f"{origin}.\n\nQuestion: {query}\n\nMost relevant evidence:\n\n{joined}"
    )
