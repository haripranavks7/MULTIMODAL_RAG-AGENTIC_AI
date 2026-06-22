from src.models import SearchResult


class WebSearchError(RuntimeError):
    pass


def search_web(query: str, max_results: int = 5) -> list[SearchResult]:
    try:
        from duckduckgo_search import DDGS
    except ImportError as exc:
        raise WebSearchError("Install duckduckgo-search to use web fallback.") from exc

    results: list[SearchResult] = []
    try:
        with DDGS() as ddgs:
            for item in ddgs.text(query, max_results=max_results):
                title = item.get("title") or "Web result"
                body = item.get("body") or ""
                href = item.get("href") or ""
                content = "\n".join(part for part in [title, body, href] if part)
                results.append(
                    SearchResult(
                        content=content,
                        score=0.0,
                        metadata={
                            "source_type": "web",
                            "source_name": title,
                            "url": href,
                        },
                    )
                )
    except Exception as exc:
        raise WebSearchError(f"Web search failed: {exc}") from exc

    return results
