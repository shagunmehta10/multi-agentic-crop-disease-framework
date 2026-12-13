"""Transparent TF-IDF retrieval over curated agricultural source records.
TF-IDF produces sparse lexical vectors, not dense semantic embeddings. Source
scope and provenance are preserved so general guidance cannot unlock a
crop/disease-specific treatment path.
"""
from __future__ import annotations

import json
import os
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
    """Load only valid, curated agricultural evidence records from JSON."""
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Agricultural knowledge base must be a JSON list.")
    return [
        item for item in payload
        if isinstance(item, dict) and validate_document(item)
    ]


def _document_text(document: dict[str, Any]) -> str:
    return " ".join(
        str(document.get(field, ""))
        for field in ("title", "crop", "disease", "content", "tags", "region")
    )


def _retrieve_chroma(
    query: str,
    docs: list[dict[str, Any]],
    top_k: int,
) -> list[dict[str, Any]]:
    """Use Chroma's local ONNX embedding function through LangChain."""
    from langchain_chroma import Chroma
    from langchain_core.documents import Document

    persist_directory = Path(
        os.getenv("CROP_DISEASE_CHROMA_PATH", "data/chroma")
    )
    persist_directory.mkdir(parents=True, exist_ok=True)
    store = Chroma(
        collection_name="agricultural_guidance",
        persist_directory=str(persist_directory),
    )

    # Upsert by stable source ID so edits to the curated JSON are reflected.
    store.add_documents(
        documents=[
            Document(
                page_content=_document_text(item),
                metadata={
                    key: value
                    for key, value in item.items()
                    if isinstance(value, (str, int, float, bool))
                },
            )
            for item in docs
        ],
        ids=[item["id"] for item in docs],
    )

    # Chroma returns distances here, not normalized relevance scores. Convert
    # them to a bounded monotonic score rather than using LangChain's cosine
    # relevance conversion, which can produce negative values for this store.
    matches = store.similarity_search_with_score(query, k=top_k)
    by_id = {item["id"]: item for item in docs}
    results = []
    for document, distance in matches:
        source_id = document.metadata.get("id")
        source = by_id.get(source_id)
        if source is None:
            continue
        nonnegative_distance = max(0.0, float(distance))
        results.append({
            **source,
            "retrieval_score": round(1.0 / (1.0 + nonnegative_distance), 6),
            "retrieval_method": "chroma_minilm_onnx",
        })
    return results


def retrieve_evidence(
    crop: str,
    disease: str,
    documents: list[dict[str, Any]] | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Retrieve traceable evidence with optional Chroma semantic search."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    docs = load_documents() if documents is None else [
        item for item in documents
        if validate_document(item)
        and item.get("source_type") != "expert_curated_dataset_knowledge_card"
    ]
    if not docs:
        return []

    query = f"{crop} {disease}".replace("_", " ").replace("___", " ")
    backend = os.getenv("CROP_DISEASE_RETRIEVAL_BACKEND", "tfidf").strip().lower()
    chroma_fallback = False
    if backend == "chroma":
        try:
            return _retrieve_chroma(query, docs, top_k)
        except ImportError:
            # Keep the API usable on lightweight Render builds where optional
            # Chroma packages are not installed; lexical retrieval remains safe.
            chroma_fallback = True

    corpus = [_document_text(item) for item in docs]
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        vectorizer = TfidfVectorizer(
            lowercase=True,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9_]+\b",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        matrix = vectorizer.fit_transform(corpus + [query])
        scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel().tolist()
        method = "tfidf_cosine"
    except ImportError:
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

    return [
        {
            **document,
            "retrieval_score": round(score, 6),
            "retrieval_method": "tfidf_cosine_fallback_chroma_unavailable" if chroma_fallback and method == "tfidf_cosine" else method,
        }
        for score, _, document in ranked[:top_k]
    ]
