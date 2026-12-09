"""Small persistent ChromaDB wrapper for a single demonstration collection."""
from __future__ import annotations

from pathlib import Path
import chromadb


def get_collection():
    directory = Path(__file__).resolve().parent.parent / ".chroma_store"
    client = chromadb.PersistentClient(path=str(directory))
    return client.get_or_create_collection(name="rag_lab_chunks", metadata={"hnsw:space": "cosine"})


def replace_chunks(chunks: list[dict], vectors, source_name: str) -> None:
    collection = get_collection()
    existing = collection.get()
    if existing["ids"]:
        collection.delete(ids=existing["ids"])
    collection.add(
        ids=[chunk["id"] for chunk in chunks],
        documents=[chunk["text"] for chunk in chunks],
        embeddings=vectors.tolist(),
        metadatas=[{"source": source_name, "chunk_number": i + 1} for i in range(len(chunks))],
    )


def query(vector, top_k: int) -> dict:
    return get_collection().query(query_embeddings=[vector.tolist()], n_results=top_k, include=["documents", "metadatas", "distances"])
