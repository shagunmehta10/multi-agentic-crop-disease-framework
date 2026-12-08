"""Transparent TF-IDF retrieval over curated agricultural source records.
TF-IDF produces sparse lexical vectors, not dense semantic embeddings. Source
scope and provenance are preserved so general guidance cannot unlock a
crop/disease-specific treatment path.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

DEFAULT_KNOWLEDGE_PATH = Path("data/knowledge_base/agricultural_guidance.json")
DEFAULT_PLANTEXPERT_PATH = Path("data/knowledge_base/plantexpertvqa_all_cards.jsonl")
PLANTEXPERT_URL = "https://huggingface.co/datasets/SyedNazmusSakib/PlantExpertVQA"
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



def _card_value(card: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        value = card.get(key)
        if value not in (None, "", [], {}):
            return value
    return None


def _plant_expert_document(card: dict[str, Any], index: int) -> dict[str, Any] | None:
    """Adapt an expert knowledge card while retaining raw fields and conservative permissions."""
    crop = _card_value(card, "crop", "crop_name", "host", "plant")
    disease = _card_value(card, "disease", "condition", "disease_name", "name")
    if isinstance(crop, dict):
        crop = _card_value(crop, "name", "common_name", "scientific_name")
    if isinstance(disease, dict):
        disease = _card_value(disease, "name", "common_name", "condition")
    if not crop or not disease:
        return None
    title = f"{crop} — {disease}"
    identifier = _card_value(card, "id", "card_id", "kb_id", "disease_id")
    if not identifier:
        digest = hashlib.sha256(json.dumps(card, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
        identifier = f"PLANTEXPERT-{digest}"
    text_fields = []
    for key, value in card.items():
        if value in (None, "", [], {}):
            continue
        text_fields.append(f"{key}: {json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value}")
    return {
        "id": f"PLANTEXPERT-{identifier}",
        "title": title,
        "crop": str(crop),
        "disease": str(disease),
        "scope": "crop_disease",
        "content": "\n".join(text_fields),
        "publisher": "PlantExpertVQA authors (structured disease knowledge card)",
        "url": PLANTEXPERT_URL,
        "source_type": "expert_curated_dataset_knowledge_card",
        "region": "not specified in card",
        "review_status": "dataset_expert_review_reported_card_level_local_review_pending",
        "treatment_authorization": False,
        "treatment_authorization_scope": "none",
        "dataset_source": "PlantExpertVQA",
        "dataset_licence": "CC BY 4.0; check constituent image licences separately",
        "raw_card": card,
    }


def _ensure_plant_expert_cards(path: Path) -> None:
    """Fetch the small CC BY 4.0 knowledge-card file on demand when absent.

    The file is cached on the service filesystem for the lifetime of the
    instance. It is context-only and never grants treatment authorization.
    """
    if path.is_file() or os.getenv("PLANTEXPERT_AUTO_DOWNLOAD", "true").lower() not in {"1", "true", "yes"}:
        return
    from huggingface_hub import hf_hub_download
    import shutil
    from tempfile import NamedTemporaryFile

    source = Path(hf_hub_download(
        repo_id="SyedNazmusSakib/PlantExpertVQA",
        filename="disease_kb/all_cards.jsonl",
        repo_type="dataset",
    ))
    path.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src, NamedTemporaryFile(dir=path.parent, prefix=".plantexpert-", delete=False) as tmp:
        shutil.copyfileobj(src, tmp)
        temporary = Path(tmp.name)
    temporary.replace(path)


def load_plant_expert_cards(path: Path = DEFAULT_PLANTEXPERT_PATH) -> list[dict[str, Any]]:
    if not path.is_file():
        try:
            _ensure_plant_expert_cards(path)
        except Exception:
            # Retrieval remains available for manually curated evidence when
            # the public dataset host is temporarily unavailable.
            return []
    if not path.is_file():
        return []
    documents = []
    with path.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                continue
            card = json.loads(line)
            if isinstance(card, dict):
                document = _plant_expert_document(card, index)
                if document and validate_document(document):
                    documents.append(document)
    return documents


def load_documents(path: Path = DEFAULT_KNOWLEDGE_PATH) -> list[dict[str, Any]]:
    """Load only curated, source-reviewed evidence records.

    Image datasets and generated/curated QA cards are deliberately excluded.
    They have separate loaders and must never be silently merged into the
    evidence corpus.
    """
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Agricultural knowledge base must be a JSON list.")
    return [
        item for item in payload
        if isinstance(item, dict) and validate_document(item)
    ]


def load_context_documents(path: Path | None = None) -> list[dict[str, Any]]:
    """Load PlantExpertVQA cards as a separate, non-authoritative context set.

    These records may help phrase follow-up questions or identify candidate
    symptoms, but must not be passed to retrieve_evidence or treatment approval.
    """
    cards_path = path or Path(os.getenv("PLANTEXPERT_KB_PATH", str(DEFAULT_PLANTEXPERT_PATH)))
    return load_plant_expert_cards(cards_path)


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
        and item.get("dataset_source") != "PlantExpertVQA"
        and item.get("source_type") != "expert_curated_dataset_knowledge_card"
    ]
    if not docs:
        return []

    query = f"{crop} {disease}".replace("_", " ").replace("___", " ")
    backend = os.getenv("CROP_DISEASE_RETRIEVAL_BACKEND", "tfidf").strip().lower()
    if backend == "chroma":
        try:
            return _retrieve_chroma(query, docs, top_k)
        except ImportError as exc:
            raise RuntimeError(
                "Chroma retrieval was requested but optional requirements-rag.txt are not installed."
            ) from exc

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
            "retrieval_method": method,
        }
        for score, _, document in ranked[:top_k]
    ]
