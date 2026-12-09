"""Gemini generation when configured, with an honest extractive fallback."""
from __future__ import annotations

import os
import re


def gemini_is_configured() -> bool:
    return bool(os.getenv("GEMINI_API_KEY"))


def generate_with_gemini(prompt: str) -> str:
    import google.generativeai as genai
    genai.configure(api_key=os.environ["GEMINI_API_KEY"])
    return genai.GenerativeModel("gemini-1.5-flash").generate_content(prompt).text


def extractive_answer(question: str, results: list[dict]) -> str:
    """A labelled fallback: pick the most keyword-aligned sentences from retrieved text."""
    words = {w.lower() for w in re.findall(r"[a-zA-Z]{3,}", question)}
    candidates = []
    for result in results:
        for sentence in re.split(r"(?<=[.!?])\s+", result["text"]):
            score = len(words.intersection(set(re.findall(r"[a-zA-Z]{3,}", sentence.lower()))))
            candidates.append((score, sentence.strip()))
    candidates.sort(reverse=True)
    selected = [sentence for score, sentence in candidates[:2] if score > 0]
    if not selected:
        return "I could not find that information in the retrieved document context."
    return " ".join(selected)


def no_rag_answer(question: str) -> str:
    return (
        "Without document retrieval, a language model may give a plausible general answer, "
        "but it cannot verify this organisation's policy. This is an illustrative no-RAG response."
    )
