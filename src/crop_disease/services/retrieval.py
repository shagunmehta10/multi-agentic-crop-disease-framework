"""Transparent TF-IDF retrieval over curated agricultural source records.

TF-IDF produces sparse lexical vectors, not dense semantic embeddings. Source
scope and provenance are preserved so general guidance cannot unlock a
crop/disease-specific treatment path.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

DEFAULT_KNOWLEDGE_PATH = Path("data/knowledge_base/agricultural_guidance.json")
TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(value: str) -> set[str]:
    return set(TOKEN_RE.findall(value.lower().replace("_", " ").replace("___", " ")))


def _valid_source_url(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    parsed = urlparse(value)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def validate_document(document: dict[str, Any]) -> bool:
    """Check the minimum metadata needed to cite a source record."""
    return bool(
        isinstance(document.get("id"), str)
        and document["id"].strip()
        and isinstance(document.get("title"), str)
        and document["title"].strip()
        and isinstance(document.get("publisher"), str)
        and document["publisher"].strip()
        and _valid_source_url(document.get("url"))
        and document.get("scope") in {"general", "crop_disease", "index_only"}
    )


def load_documents(path: Path = DEFAULT_KNOWLEDGE_PATH) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Agricultural knowledge base must be a JSON list.")
    return [item for item in payload if isinstance(item, dict) and validate_document(item)]


def _document_text(document: dict[str, Any]) -> str:
    return " ".join(
        str(document.get(field, ""))
        for field in ("title", "crop", "disease", "content", "tags", "region")
    )


def retrieve_evidence(
    crop: str,
    disease: str,
    documents: list[dict[str, Any]] | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Rank source records with TF-IDF sparse vectors and cosine similarity."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    docs = load_documents() if documents is None else [
        item for item in documents if validate_document(item)
    ]
    if not docs:
        return []

    corpus = [_document_text(item) for item in docs]
    query = f"{crop} {disease}".replace("_", " ").replace("___", " ")

    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        vectorizer = TfidfVectorizer(
            lowercase=True,
            token_pattern=r"(?u)\\b[a-zA-Z][a-zA-Z0-9_]+\\b",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        matrix = vectorizer.fit_transform(corpus + [query])
        scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel().tolist()
        method = "tfidf_cosine"
    except ImportError:
        # Keep the API usable without the optional ML requirements.
        query_tokens = _tokens(query)
        scores = [
            len(query_tokens & _tokens(text)) / max(1, len(query_tokens | _tokens(text)))
            for text in corpus
        ]
        method = "lexical_fallback"

    ranked = []
    for index, (document, score) in enumerate(zip(docs, scores)):
        if score > 0 or document.get("scope") == "general":
            ranked.append((float(score), index, document))
    ranked.sort(key=lambda item: (item[0], item[2].get("scope") == "crop_disease"), reverse=True)

    results = []
    for score, _, document in ranked[:top_k]:
        results.append({
            **document,
            "retrieval_score": round(score, 6),
            "retrieval_method": method,
        })
    return results
