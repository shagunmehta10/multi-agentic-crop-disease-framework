"""Small, transparent local retrieval layer for curated agricultural sources.

This is deliberately conservative: generic IPM material can inform context, but
cannot count as disease-specific evidence for treatment recommendations.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

DEFAULT_KNOWLEDGE_PATH = Path("data/knowledge_base/agricultural_guidance.json")
TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(value: str) -> set[str]:
    return set(TOKEN_RE.findall(value.lower().replace("_", " ").replace("___", " ")))


def load_documents(path: Path = DEFAULT_KNOWLEDGE_PATH) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Agricultural knowledge base must be a JSON list.")
    return [item for item in payload if isinstance(item, dict)]


def retrieve_evidence(
    crop: str,
    disease: str,
    documents: list[dict[str, Any]] | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Retrieve relevant source records, preserving scope and provenance."""
    docs = load_documents() if documents is None else documents
    query_tokens = _tokens(f"{crop} {disease}")
    ranked: list[tuple[int, dict[str, Any]]] = []
    for document in docs:
        searchable = " ".join(
            str(document.get(field, ""))
            for field in ("title", "crop", "disease", "content", "tags")
        )
        doc_tokens = _tokens(searchable)
        scope = document.get("scope", "general")
        overlap = len(query_tokens & doc_tokens)
        # Generic IPM records are useful context, but must not masquerade as
        # crop/disease-specific evidence.
        score = overlap + (2 if scope == "crop_disease" and overlap else 0)
        if scope == "general":
            score = max(score, 1)
        if score:
            ranked.append((score, {**document, "retrieval_score": score}))
    ranked.sort(key=lambda item: (item[0], item[1].get("scope") == "crop_disease"), reverse=True)
    return [item for _, item in ranked[:top_k]]
