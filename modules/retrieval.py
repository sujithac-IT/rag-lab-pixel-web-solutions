"""Retrieval result shaping and prompt construction."""
from __future__ import annotations


def results_from_query(raw: dict) -> list[dict]:
    documents = raw.get("documents", [[]])[0]
    metadata = raw.get("metadatas", [[]])[0]
    distances = raw.get("distances", [[]])[0]
    return [
        {"text": text, "metadata": meta, "distance": distance, "similarity": max(0.0, 1 - distance)}
        for text, meta, distance in zip(documents, metadata, distances)
    ]


def build_prompt(question: str, results: list[dict]) -> str:
    context = "\n\n".join(f"[Source {r['metadata']['chunk_number']}] {r['text']}" for r in results)
    return (
        "Answer only from the supplied context. If the answer is absent, say that clearly. "
        f"\n\nCONTEXT:\n{context}\n\nQUESTION: {question}\nANSWER:"
    )
