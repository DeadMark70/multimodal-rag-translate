"""Adapt the shared V10 result to ordinary chat without the legacy planner."""

from collections.abc import Sequence
from typing import Any

from core.llm_factory import llm_runtime_override
from data_base.agentic_chat_service import build_query_resolution_question
from data_base.agentic_v10.subquery_pipeline_service import AgenticV10PipelineService
from data_base.rag_pipeline_schemas import ProgressCallback, RAGResult
from data_base.schemas import (
    AskRequest, SourceDetail, V10AuditSummary, V10CoverageRowSummary,
    V10DrillDownSourceSummary, V10DrillDownSummary,
)


def build_v10_chat_summary(
    agent_trace: dict[str, Any] | None, *, source_details: Sequence[SourceDetail] = (),
) -> V10AuditSummary | None:
    """Project the evaluation trace onto the public chat contract."""
    v10 = (agent_trace or {}).get("agentic_v10")
    if not isinstance(v10, dict) or not ("decomposition" in v10 or "coverage_audit" in v10):
        return None
    decomposition = v10.get("decomposition") or {}
    pack = v10.get("context_pack") or {}
    audit = v10.get("coverage_audit") or {}
    payload = audit.get("structured_payload") or {}
    requirements = {row["id"]: row for row in payload.get("requirements", [])}
    rows = []
    for cell in payload.get("entity_criterion_matrix", []):
        requirement = requirements.get(cell["requirement_id"])
        if requirement:
            rows.append(V10CoverageRowSummary(
                requirement_id=cell["requirement_id"], entity=requirement["entity"],
                criterion=requirement["criterion"], coverage=cell["coverage"],
                reference_ids=cell.get("reference_ids", []),
            ))

    drill_summary = None
    drill = v10.get("drill_down")
    if drill:
        sources = {source.reference_id: source for source in source_details if source.reference_id}
        added = []
        for mapping in drill.get("source_document_mapping", []):
            ref = mapping["reference_id"]
            source = sources.get(ref)
            doc = mapping["document"]
            page = doc.get("page")
            added.append(V10DrillDownSourceSummary(
                reference_id=ref, doc_id=source.doc_id if source else doc["doc_id"],
                filename=source.filename if source else None,
                page=source.page if source else (page if isinstance(page, int) and page >= 1 else None),
            ))
        drill_summary = V10DrillDownSummary(
            attempted=drill["attempted"], priority_gap=drill.get("priority_gap"),
            query=drill["query"], new_evidence_count=drill["new_evidence_count"], added_sources=added,
        )
    return V10AuditSummary(
        response_status=v10["response_status"], route=audit.get("route", ""),
        used_decomposition_fallback=decomposition.get("used_fallback", False),
        sub_queries=decomposition.get("sub_queries", []),
        initial_top1_count=pack.get("top1_evidence_count", 0),
        neighbor_evidence_count=pack.get("neighbor_evidence_count", 0),
        final_evidence_count=pack.get("final_evidence_count", 0),
        coverage_validated=(audit.get("reference_validation") or {}).get("validated", False),
        coverage_matrix=rows, drill_down=drill_summary, latency_ms=agent_trace.get("latency_ms"),
    )


async def answer_agentic_chat(
    request: AskRequest,
    user_id: str,
    *,
    progress_callback: ProgressCallback | None = None,
) -> RAGResult:
    # Match the evaluation preset default instead of the legacy planner's 512
    # and synthesizer's 2048-token limits, which also count thinking tokens.
    with llm_runtime_override(max_output_tokens=8192):
        result = await AgenticV10PipelineService().execute(
            question=request.question,
            user_id=user_id,
            authorized_doc_ids=request.doc_ids,
            decomposition_question=build_query_resolution_question(
                question=request.question,
                history=[
                    {"role": message.role.value, "content": message.content}
                    for message in request.history or []
                ],
            ),
            progress_callback=progress_callback,
        )
    if not result.answer.strip():
        raise RuntimeError("V10 did not produce an answer")

    # Reference numbers can have gaps after V10 filters its initial evidence.
    # Keep their original IDs instead of renumbering the retained source list.
    references = result.agent_trace["agentic_v10"]["context_pack"][
        "final_reference_ids"
    ]
    documents = [
        document.model_copy(
            update={"metadata": {**document.metadata, "reference_id": reference}}
        )
        for document, reference in zip(result.documents, references, strict=True)
    ]
    return result._replace(documents=documents)
