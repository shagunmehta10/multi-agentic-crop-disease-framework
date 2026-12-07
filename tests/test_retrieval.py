import json

from crop_disease.services.retrieval import load_documents, retrieve_evidence


def test_retrieval_returns_provenance_and_general_scope():
    docs = [{
        "id": "FAO-IPM",
        "title": "Integrated Pest Management",
        "crop": "all",
        "disease": "general",
        "scope": "general",
        "content": "Prevention and monitoring are important.",
        "url": "https://example.org/ipm",
        "publisher": "FAO",
    }]
    results = retrieve_evidence("Tomato", "Early blight", docs)
    assert results
    assert results[0]["id"] == "FAO-IPM"
    assert results[0]["scope"] == "general"
    assert results[0]["url"] == "https://example.org/ipm"


def test_retrieval_ranks_disease_specific_evidence_first():
    docs = [
        {"id": "general", "scope": "general", "title": "Plant health", "content": "General crop guidance"},
        {"id": "specific", "scope": "crop_disease", "crop": "Tomato", "disease": "Early blight", "content": "Tomato early blight management"},
    ]
    results = retrieve_evidence("Tomato", "Early blight", docs)
    assert results[0]["id"] == "specific"


def test_load_documents_reads_curated_json_file(tmp_path):
    path = tmp_path / "kb.json"
    path.write_text(json.dumps([{"id": "one"}]), encoding="utf-8")
    assert load_documents(path) == [{"id": "one"}]
