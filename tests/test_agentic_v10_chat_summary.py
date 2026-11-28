from data_base.agentic_v10.chat import build_v10_chat_summary
from data_base.schemas import SourceDetail


def test_minimal_trace_has_no_summary():
    assert build_v10_chat_summary({"agentic_v10": {"context_pack": {}}}) is None


def test_summary_projects_only_public_fields_and_resolves_final_sources():
    trace = {"latency_ms": 540, "agentic_v10": {
        "response_status": "complete",
        "decomposition": {"used_fallback": True, "prompt_messages": ["private"]},
        "context_pack": {"final_evidence_count": 2, "rendered_context": "private"},
        "coverage_audit": {
            "route": "conditional_drill_down", "reference_validation": {"validated": True},
            "structured_payload": {
                "requirements": [{"id": "R1", "entity": "A", "criterion": "speed"}],
                "entity_criterion_matrix": [{"requirement_id": "R1", "coverage": "partial", "reference_ids": ["[Ref 2]"]}],
            },
        },
        "drill_down": {
            "attempted": True, "query": "speed", "new_evidence_count": 1, "raw_candidates": ["private"],
            "source_document_mapping": [{"reference_id": "[Ref 5]", "document": {"doc_id": "a", "content": "private"}}],
        },
    }}
    source = SourceDetail(doc_id="a", filename="paper.pdf", page=8, reference_id="[Ref 5]", snippet="private")
    summary = build_v10_chat_summary(trace, source_details=[source])
    assert summary.coverage_matrix[0].entity == "A"
    assert summary.coverage_matrix[0].reference_ids == ["[Ref 2]"]
    assert summary.drill_down.added_sources[0].model_dump() == {
        "reference_id": "[Ref 5]", "doc_id": "a", "filename": "paper.pdf", "page": 8,
    }
    assert summary.coverage_validated and summary.used_decomposition_fallback
    assert all(key not in summary.model_dump_json() for key in ("private", "prompt_messages", "rendered_context", "raw_candidates"))
