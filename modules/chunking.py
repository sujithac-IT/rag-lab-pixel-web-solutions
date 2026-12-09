"""Deliberately transparent fixed-size character chunking."""
from __future__ import annotations


def fixed_size_chunks(text: str, chunk_size: int, overlap: int) -> list[dict]:
    if not text or not text.strip():
        raise ValueError("Add a document before creating chunks.")
    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")
    chunks, start, index = [], 0, 1
    text = text.strip()
    while start < len(text):
        end = min(start + chunk_size, len(text))
        # Prefer a human-readable boundary, but keep the configured maximum.
        if end < len(text):
            boundary = max(text.rfind("\n", start, end), text.rfind(" ", start, end))
            if boundary > start + chunk_size // 2:
                end = boundary + 1
        content = text[start:end].strip()
        if content:
            chunks.append({"id": f"chunk_{index}", "text": content, "start": start, "end": end})
            index += 1
        if end >= len(text):
            break
        start = end - overlap
    return chunks
