# Structured case-report contract

Every terminal path in the LangGraph diagnosis workflow ends at the reporting node. The node attaches a JSON-safe \`case_report\` object to the shared state. The existing top-level state keys remain available for compatibility.

## Response shape

\`\`\`json
{
  "status": "evidence_insufficient",
  "case_report": {
    "schema_version": "1.0",
    "status": "evidence_insufficient",
    "diagnosis": {
      "crop": "Tomato",
      "disease": "Early blight",
      "confidence": 0.82,
      "interpretation": "Research model prediction only; not a confirmed diagnosis."
    },
    "reasoning": null,
    "evidence": {
      "status": "disease_specific_evidence_missing",
      "source_count": 1,
      "sources": [],
      "scope_note": "Retrieved records are references, not endorsements."
    },
    "weather": {
      "available": false,
      "interpretation": "Environmental context only; does not establish disease causation."
    },
    "treatment": null,
    "follow_up": null,
    "messages": [],
    "limitations": []
  }
}
\`\`\`

The values above are illustrative, not measured results or a live API response.

## Field meanings

| Field | Meaning |
|---|---|
| \`schema_version\` | Version of the report contract |
| \`status\` | Terminal workflow status |
| \`diagnosis\` | Prediction metadata, explicitly not an expert-confirmed diagnosis |
| \`reasoning\` | Context summary emitted by the reasoning agent |
| \`evidence.status\` | Evidence gate result |
| \`evidence.sources\` | Deduplicated source citation metadata |
| \`matches_predicted_crop_and_disease\` | Exact normalized crop and disease comparison |
| \`treatment\` | Review gate status; never a pesticide prescription |
| \`weather\` | Optional weather context with a no-causation qualification |
| \`follow_up\` | User-reported follow-up, not automated progression |
| \`limitations\` | Persistent interpretation safeguards |

## Evidence handling

Only source records passing the retrieval service's metadata validation are included. Citation URLs must be HTTP(S). Duplicate source IDs are removed. Source records are marked as matching or not matching the predicted crop and disease. A source marked abstract-only or not treatment-authorized remains visible as a citation but cannot be presented as an approved treatment source.

The report does not reproduce arbitrary retrieved source text. It exposes a bounded citation record (identifier, title, publisher, URL, scope and selected provenance fields). Treat source URLs as untrusted external references and verify their current availability and regional applicability.

## Status behavior

- Missing image or unavailable model: report exists with \`diagnosis: null\`.
- Low confidence, invalid inference, or crop mismatch: report exists without a diagnosis payload.
- Missing disease-specific evidence: report records the evidence gate and does not include a treatment plan.
- Matching reviewed evidence: treatment stage remains an expert-review gate; it does not create a pesticide prescription.
- Follow-up trend: report labels the trend as user-reported.
- Experimental mask comparison remains a separate endpoint and is not silently converted into a validated progression score.

## Compatibility and versioning

The API continues to return the existing workflow state keys. Consumers should read \`case_report.schema_version\` and rely on the report object for stable presentation. Additive fields may be introduced within a schema version only when they do not change existing field meaning; breaking changes require a new schema version.
