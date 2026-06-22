import re


def normalize_text(text: str) -> str:
    """Normalize whitespace while preserving sentence boundaries."""
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 120) -> list[dict[str, int | str]]:
    """Split text into overlapping chunks with character offsets."""
    clean_text = normalize_text(text)
    if not clean_text:
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    chunks: list[dict[str, int | str]] = []
    start = 0
    text_length = len(clean_text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        if end < text_length:
            paragraph_break = clean_text.rfind("\n\n", start, end)
            sentence_break = max(
                clean_text.rfind(". ", start, end),
                clean_text.rfind("? ", start, end),
                clean_text.rfind("! ", start, end),
            )
            split_at = paragraph_break if paragraph_break > start + 200 else sentence_break
            if split_at > start + 200:
                end = split_at + 1

        chunk = clean_text[start:end].strip()
        if chunk:
            chunks.append({"text": chunk, "char_start": start, "char_end": end})

        if end >= text_length:
            break
        start = max(end - overlap, start + 1)

    return chunks
