"""
RAG Question Answering Router

Provides API endpoints for RAG-based question answering,
including enhanced research mode with Plan-and-Solve agents.
"""

# Standard library
import asyncio
import logging
import time
from contextlib import suppress
from typing import Optional, List

# Third-party
from fastapi import APIRouter, Depends, BackgroundTasks
from pydantic import BaseModel, Field

# Local application
from core.auth import get_current_user_id
from core.runtime_config import RuntimeInfoResponse, get_public_runtime_profile, get_runtime_provider_config
from core.errors import AppError, ErrorCode
from core.llm_factory import chat_llm_settings
from data_base.citations import build_source_details
from data_base.RAG_QA_service import initialize_llm_service, rag_answer_question, RAGResult
from data_base.repository import insert_chat_log, insert_query_log
from data_base.reranker import DocumentReranker, initialize_reranker
from data_base.vector_store_manager import initialize_embeddings
from data_base.schemas import (
    AskRequest,
    EnhancedAskResponse,
    EvaluationMetrics,
    FaithfulnessLevel,
)
from agents.planner import plan_research
from agents.synthesizer import synthesize_results, SubTaskResult
from agents.evaluator import RAGEvaluator
from data_base.schemas_deep_research import (
    ResearchPlanRequest,
    ResearchPlanResponse,
    ExecutePlanRequest,
    ExecutePlanResponse,
)
from data_base.schemas_agentic_chat import AgenticBenchmarkStreamRequest
from data_base.deep_research_service import get_deep_research_service
from data_base.agentic_chat_service import get_agentic_chat_service
from data_base.agentic_v10.chat import answer_agentic_chat, build_v10_chat_summary
from data_base.sse_events import (
    ErrorData,
    PhaseUpdateData,
    SSEEventType,
    format_sse_event,
)

# Configure logging
logger = logging.getLogger(__name__)

router = APIRouter(dependencies=[Depends(chat_llm_settings)])

# --- Constants ---

MAX_HISTORY_LENGTH = 10  # Maximum conversation history messages to accept


class ResearchRequest(BaseModel):
    """Request model for research queries."""
    question: str
    max_subtasks: int = 5
    enable_reranking: bool = True
    enable_graph_planning: bool = False  # Enable graph-aware task planning


class SubTaskResponse(BaseModel):
    """Response for a single sub-task."""
    id: int
    question: str
    answer: str
    sources: list[str] = Field(default_factory=list)


class ResearchResponse(BaseModel):
    """Response model for research queries."""
    question: str
    summary: str
    detailed_answer: str
    sub_tasks: list[SubTaskResponse]
    all_sources: list[str]
    confidence: float


_ASK_PHASE_LABELS = {
    "query_expansion": "正在擴展查詢",
    "retrieval": "正在檢索文件",
    "reranking": "正在重排序結果",
    "graph_context": "正在分析圖譜上下文",
    "answer_generation": "正在生成回答",
    "coverage_check": "正在檢查證據是否完整",
    "drilldown": "正在補查缺少的證據",
}


def _validate_ask_history(request: AskRequest) -> None:
    """Validate ask request invariants shared by sync and streaming flows."""
    if request.history and len(request.history) > MAX_HISTORY_LENGTH:
        raise AppError(
            code=ErrorCode.BAD_REQUEST,
            message=f"History too long; max {MAX_HISTORY_LENGTH} messages",
            status_code=400,
        )


async def _run_contextual_ask(
    request: AskRequest,
    background_tasks: BackgroundTasks,
    user_id: str,
    *,
    progress_callback=None,
) -> EnhancedAskResponse:
    """Execute the ordinary ask flow for both sync and SSE endpoints."""
    t1 = time.perf_counter()
    _validate_ask_history(request)

    history_count = len(request.history) if request.history else 0
    logger.info(
        "Context-aware RAG: history=%s, hyde=%s, multi_query=%s, evaluation=%s, graph_rag=%s",
        history_count,
        request.enable_hyde,
        request.enable_multi_query,
        request.enable_evaluation,
        request.enable_graph_rag,
    )

    try:
        if request.rag_mode == "agentic_v10":
            rag_result = await answer_agentic_chat(
                request, user_id, progress_callback=progress_callback,
            )
        else:
            rag_result = await rag_answer_question(
                question=request.question,
                user_id=user_id,
                doc_ids=request.doc_ids,
                history=request.history,
                enable_reranking=request.enable_reranking,
                enable_hyde=request.enable_hyde,
                enable_multi_query=request.enable_multi_query,
                return_docs=True,
                enable_graph_rag=request.enable_graph_rag,
                graph_search_mode=request.graph_search_mode,
                plain_mode=True,
                progress_callback=progress_callback,
            )

        if isinstance(rag_result, RAGResult):
            answer = rag_result.answer
            sources = rag_result.source_doc_ids
            docs = rag_result.documents
        else:
            answer, sources = rag_result
            docs = []

        t2 = time.perf_counter()
        logger.info(
            "Context-aware answer in %.2fs, source_count=%s",
            t2 - t1,
            len(sources),
        )

        background_tasks.add_task(
            _log_query_to_supabase,
            user_id=user_id,
            question=request.question,
            answer=answer,
            has_history=history_count > 0,
        )

        source_details = await build_source_details(docs, sources, user_id=user_id)
        if not request.enable_evaluation or request.rag_mode == "agentic_v10":
            return EnhancedAskResponse(
                question=request.question,
                answer=answer,
                sources=source_details,
                metrics=None,
                agentic_execution_version="v10" if request.rag_mode == "agentic_v10" else None,
                v10_summary=build_v10_chat_summary(rag_result.agent_trace, source_details=source_details)
                if request.rag_mode == "agentic_v10" else None,
            )

        logger.info("Running Self-RAG evaluation with reused documents...")
        try:
            evaluator = RAGEvaluator()
            eval_result = await evaluator.evaluate_detailed(
                question=request.question,
                documents=docs,
                answer=answer,
            )

            if eval_result.evaluation_failed:
                faithfulness = FaithfulnessLevel.evaluation_failed
            elif eval_result.accuracy >= 8:
                faithfulness = FaithfulnessLevel.grounded
            elif eval_result.accuracy >= 6:
                faithfulness = FaithfulnessLevel.uncertain
            else:
                faithfulness = FaithfulnessLevel.hallucinated

            metrics = EvaluationMetrics(
                faithfulness=faithfulness,
                confidence_score=eval_result.confidence,
                evaluation_reason=eval_result.reason if eval_result.reason else None,
                accuracy=eval_result.accuracy,
                completeness=eval_result.completeness,
                clarity=eval_result.clarity,
                weighted_score=eval_result.weighted_score,
                suggestion=eval_result.suggestion if eval_result.suggestion else None,
                is_passing=eval_result.is_passing,
            )

            t3 = time.perf_counter()
            logger.info(
                "Evaluation complete in %.2fs: %s, confidence=%.2f",
                t3 - t2,
                faithfulness.value,
                eval_result.confidence,
            )
        except (RuntimeError, ValueError) as e:
            logger.warning("Evaluation failed: error_type=%s", type(e).__name__)
            metrics = EvaluationMetrics(
                faithfulness=FaithfulnessLevel.evaluation_failed,
                confidence_score=0.5,
                evaluation_reason="Evaluation failed",
            )

        return EnhancedAskResponse(
            question=request.question,
            answer=answer,
            sources=source_details,
            metrics=metrics,
        )
    except (RuntimeError, ValueError) as e:
        logger.error("Context-aware RAG failed: error_type=%s", type(e).__name__)
        raise AppError(
            code=ErrorCode.PROCESSING_ERROR,
            message="Failed to answer question with context",
            status_code=500,
        ) from e


async def _emit_ask_phase(queue: "asyncio.Queue[dict | None]", stage: str, details: dict | None = None) -> None:
    """Emit a phase_update event for chat ask streaming."""
    await queue.put(
        format_sse_event(
            SSEEventType.PHASE_UPDATE,
            PhaseUpdateData(stage=stage, label=_ASK_PHASE_LABELS.get(stage), details=details),
        )
    )


# --- Startup ---

async def on_startup_rag_init() -> None:
    """
    Initializes RAG components during application startup.

    Initializes:
    - Embedding model (Google Gemini Embedding API)
    - LLM service (Gemini)
    - Reranker model (Jina v3, non-fatal warmup)
    """
    logger.info("=== Initializing RAG components ===")
    try:
        # 1. Initialize Embedding Model (Google API)
        await initialize_embeddings()

        # 2. Initialize LLM (API Client)
        await initialize_llm_service()

        # 3. Initialize reranker (graceful degradation on failure)
        try:
            await initialize_reranker()
        except (RuntimeError, ImportError, OSError, ValueError) as exc:
            logger.warning(
                "Reranker warmup failed; continuing without reranking: error_type=%s | state=%s",
                type(exc).__name__,
                DocumentReranker.runtime_metadata(reason="startup_warmup_failed"),
            )

        logger.info("=== RAG components ready ===")
    except (RuntimeError, ImportError, OSError) as e:
        logger.error("RAG initialization failed: error_type=%s", type(e).__name__)
        raise


# --- Endpoints ---

@router.get("/runtime-info", response_model=RuntimeInfoResponse)
async def runtime_info(user_id: str = Depends(get_current_user_id)) -> RuntimeInfoResponse:
    """Return public deployment settings to authenticated chat clients."""
    return get_public_runtime_profile(get_runtime_provider_config())

@router.post("/ask", response_model=EnhancedAskResponse)
async def ask_question_with_context(
    request: AskRequest,
    background_tasks: BackgroundTasks,
    user_id: str = Depends(get_current_user_id)
) -> EnhancedAskResponse:
    """
    Context-aware question answering with conversation history.

    This enhanced endpoint supports:
    - Conversation history for multi-turn dialogue
    - Advanced retrieval options (HyDE, Multi-Query)
    - Document filtering
    - Optional Self-RAG evaluation (enable_evaluation=True)

    When enable_evaluation=True, returns EnhancedAskResponse with:
    - Detailed source citations (page, snippet, score)
    - Responsibility metrics (faithfulness, confidence)

    Args:
        request: AskRequest with question, history, and options.
        background_tasks: FastAPI BackgroundTasks for async logging.
        user_id: Authenticated user ID (injected).

    Returns:
        EnhancedAskResponse.

    Raises:
        HTTPException: 400 if history too long, 500 if answering fails.
    """
    return await _run_contextual_ask(
        request=request,
        background_tasks=background_tasks,
        user_id=user_id,
    )


@router.post("/ask/stream")
async def ask_question_with_context_stream(
    request: AskRequest,
    background_tasks: BackgroundTasks,
    user_id: str = Depends(get_current_user_id),
):
    """
    Context-aware question answering with SSE progress updates.

    Event types:
    - phase_update: One of query_expansion / retrieval / reranking / graph_context / answer_generation
    - complete: Final EnhancedAskResponse payload
    - error: Error occurred during processing
    """
    from sse_starlette.sse import EventSourceResponse

    _validate_ask_history(request)
    logger.info("Starting streaming ask")

    async def event_generator():
        queue: asyncio.Queue[dict | None] = asyncio.Queue()

        async def run_ask() -> None:
            try:
                response = await _run_contextual_ask(
                    request=request,
                    background_tasks=background_tasks,
                    user_id=user_id,
                    progress_callback=lambda stage, details=None: _emit_ask_phase(
                        queue, stage, details if request.rag_mode == "agentic_v10" else None,
                    ),
                )
                await queue.put(format_sse_event(SSEEventType.COMPLETE, response))
            except AppError as exc:
                logger.error(
                    "Streaming ask failed: error_code=%s",
                    exc.code.value,
                )
                await queue.put(
                    format_sse_event(
                        SSEEventType.ERROR,
                        ErrorData(message=exc.message),
                    )
                )
            except (RuntimeError, ValueError) as exc:
                logger.error(
                    "Streaming ask failed: error_type=%s",
                    type(exc).__name__,
                )
                await queue.put(
                    format_sse_event(
                        SSEEventType.ERROR,
                        ErrorData(message="Streaming ask failed"),
                    )
                )
            finally:
                await queue.put(None)

        task = asyncio.create_task(run_ask())

        try:
            while True:
                event = await queue.get()
                if event is None:
                    break
                yield event
        finally:
            if not task.done():
                task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    return EventSourceResponse(event_generator(), background=background_tasks)


async def _log_query_to_supabase(
    user_id: str,
    question: str,
    answer: str,
    has_history: bool,
    faithfulness: Optional[str] = None,
    confidence: Optional[float] = None,
    response_time_ms: Optional[int] = None,
    doc_ids: Optional[List[str]] = None,
) -> None:
    """
    Background task to log query to Supabase.

    Logs to both chat_logs (legacy) and query_logs (new analytics).

    Args:
        user_id: User's ID.
        question: The question asked.
        answer: The answer generated.
        has_history: Whether conversation history was used.
        faithfulness: Evaluation result ('grounded', 'hallucinated', 'uncertain').
        confidence: Confidence score (0.0-1.0).
        response_time_ms: Response time in milliseconds.
        doc_ids: List of document IDs used.
    """
    # Log to chat_logs (legacy table)
    try:
        await insert_chat_log(
            user_id=user_id,
            question=question,
            answer=answer,
        )
        logger.debug("Chat log saved to Supabase (background)")
    except AppError as e:
        logger.warning("Failed to save chat log: error_code=%s", e.code.value)

    # Log to query_logs (new analytics table)
    try:
        await insert_query_log(
            user_id=user_id,
            question=question,
            answer=answer[:500] if answer else None,  # Truncate for storage
            has_history=has_history,
            faithfulness=faithfulness,
            confidence=confidence,
            response_time_ms=response_time_ms,
            doc_ids=doc_ids,
        )
        logger.debug("Query log saved to Supabase (background)")
    except AppError as e:
        # Non-fatal: table might not exist yet
        logger.debug(
            "Failed to save to query_logs: error_code=%s",
            e.code.value,
        )




@router.post("/research", response_model=ResearchResponse)
async def research_question(
    request: ResearchRequest,
    user_id: str = Depends(get_current_user_id)
) -> ResearchResponse:
    """
    Performs deep research on a complex question using Plan-and-Solve.

    This endpoint:
    1. Decomposes the question into sub-tasks
    2. Runs RAG on each sub-task
    3. Synthesizes results into a research report

    Args:
        request: Research request with question and options.
        user_id: Authenticated user ID (injected).

    Returns:
        ResearchResponse with summary, detailed answer, and sub-task results.

    Raises:
        HTTPException: 500 if research fails.
    """
    t1 = time.perf_counter()
    logger.info(
        "Research query received: max_subtasks=%s, reranking=%s, graph_planning=%s",
        request.max_subtasks,
        request.enable_reranking,
        request.enable_graph_planning,
    )

    try:
        # Step 1: Plan - decompose into sub-tasks
        plan = await plan_research(
            question=request.question,
            enabled=True,
            max_subtasks=request.max_subtasks,
            enable_graph_planning=request.enable_graph_planning,
        )
        
        logger.info(f"Planned {len(plan.sub_tasks)} sub-tasks")

        # Step 2: Execute - run RAG on each sub-task
        sub_results: List[SubTaskResult] = []
        
        for task in plan.sub_tasks:
            try:
                # Enable GraphRAG for graph_analysis type subtasks
                use_graph = task.task_type == "graph_analysis"
                
                answer, sources = await rag_answer_question(
                    question=task.question,
                    user_id=user_id,
                    enable_reranking=request.enable_reranking,
                    enable_crag=True,
                    enable_graph_rag=use_graph,
                    graph_search_mode="generic" if use_graph else "auto",
                    plain_mode=False,
                    graph_execution_hints={
                        "stage_hint": "exploration",
                        "task_type_hint": task.task_type,
                        "prefer_global": use_graph,
                        "prefer_local": not use_graph,
                    },
                )
                
                sub_results.append(SubTaskResult(
                    task_id=task.id,
                    question=task.question,
                    answer=answer,
                    sources=sources,
                    confidence=1.0,
                ))
            except (RuntimeError, ValueError) as e:
                logger.warning(
                    "Sub-task %s failed: error_type=%s",
                    task.id,
                    type(e).__name__,
                )
                sub_results.append(SubTaskResult(
                    task_id=task.id,
                    question=task.question,
                    answer=f"無法回答此子問題: {e}",
                    sources=[],
                    confidence=0.0,
                ))

        # Step 3: Synthesize - combine results
        report = await synthesize_results(
            original_question=request.question,
            sub_results=sub_results,
            enabled=len(sub_results) > 1,
        )

        t2 = time.perf_counter()
        logger.info(f"Research completed in {t2 - t1:.2f}s")

        # Build response
        sub_task_responses = [
            SubTaskResponse(
                id=r.task_id,
                question=r.question,
                answer=r.answer,
                sources=r.sources,
            )
            for r in sub_results
        ]

        return ResearchResponse(
            question=request.question,
            summary=report.summary,
            detailed_answer=report.detailed_answer,
            sub_tasks=sub_task_responses,
            all_sources=report.all_sources,
            confidence=report.confidence,
        )

    except Exception as e:
        logger.error("Research failed: error_type=%s", type(e).__name__)
        raise AppError(
            code=ErrorCode.PROCESSING_ERROR,
            message="Research request failed",
            status_code=500,
        )


# --- Interactive Deep Research Endpoints ---

@router.post("/plan", response_model=ResearchPlanResponse)
async def generate_research_plan(
    request: ResearchPlanRequest,
    user_id: str = Depends(get_current_user_id)
) -> ResearchPlanResponse:
    """
    Generates a research plan for user confirmation.
    
    This is the first phase of interactive deep research.
    Returns a list of sub-tasks that the user can review, modify,
    or remove before execution.
    
    Args:
        request: Research plan request with question and options.
        user_id: Authenticated user ID (injected).
        
    Returns:
        ResearchPlanResponse with editable sub-tasks.
        
    Raises:
        HTTPException: 500 if planning fails.
    """
    t1 = time.perf_counter()
    logger.info(
        "Generating research plan: document_scope_count=%s, graph_planning=%s",
        len(request.doc_ids or []),
        request.enable_graph_planning,
    )
    
    try:
        service = get_deep_research_service()
        plan = await service.generate_plan(
            question=request.question,
            user_id=user_id,
            doc_ids=request.doc_ids,
            enable_graph_planning=request.enable_graph_planning,
        )
        
        t2 = time.perf_counter()
        logger.info(f"Plan generated in {t2 - t1:.2f}s with {len(plan.sub_tasks)} tasks")
        
        return plan
        
    except (RuntimeError, ValueError) as e:
        logger.error("Plan generation failed: error_type=%s", type(e).__name__)
        raise AppError(
            code=ErrorCode.PROCESSING_ERROR,
            message="Failed to generate research plan",
            status_code=500,
        )


@router.post("/execute", response_model=ExecutePlanResponse)
async def execute_research_plan(
    request: ExecutePlanRequest,
    user_id: str = Depends(get_current_user_id)
) -> ExecutePlanResponse:
    """
    Executes a user-confirmed research plan with drill-down.
    
    This is the second phase of interactive deep research.
    Runs the confirmed sub-tasks, identifies knowledge gaps,
    and performs recursive drill-down up to max_iterations.
    
    Args:
        request: Confirmed execution request with sub-tasks.
        user_id: Authenticated user ID (injected).
        
    Returns:
        ExecutePlanResponse with complete research results.
        
    Raises:
        HTTPException: 400 if no tasks provided, 500 if execution fails.
    """
    t1 = time.perf_counter()
    enabled_count = sum(1 for t in request.sub_tasks if t.enabled)
    logger.info(
        "Executing research plan: %s/%s tasks enabled, max_iter=%s",
        enabled_count,
        len(request.sub_tasks),
        request.max_iterations,
    )
    
    if not request.sub_tasks:
        raise AppError(
            code=ErrorCode.BAD_REQUEST,
            message="At least one sub-task is required",
            status_code=400,
        )
    
    try:
        service = get_deep_research_service()
        result = await service.execute_plan(
            request=request,
            user_id=user_id,
        )
        
        t2 = time.perf_counter()
        logger.info(
            f"Research executed in {t2 - t1:.2f}s: "
            f"{len(result.sub_tasks)} tasks, "
            f"{result.total_iterations} drill-down iterations"
        )
        
        return result
        
    except (RuntimeError, ValueError) as e:
        logger.error("Research execution failed: error_type=%s", type(e).__name__)
        raise AppError(
            code=ErrorCode.PROCESSING_ERROR,
            message="Failed to execute research plan",
            status_code=500,
        )


@router.post("/execute/stream")
async def execute_research_plan_stream(
    request: ExecutePlanRequest,
    user_id: str = Depends(get_current_user_id)
):
    """
    Executes research plan with SSE streaming progress updates.
    
    This endpoint uses Server-Sent Events (SSE) to stream real-time
    progress updates during deep research execution.
    
    Event types:
    - plan_confirmed: Research started
    - task_start: Sub-task execution started
    - task_phase_update: Sub-task runtime stage changed
    - task_done: Sub-task completed
    - drilldown_start: Drill-down iteration started
    - drilldown_task_start: Drill-down task started
    - drilldown_task_done: Drill-down task completed
    - synthesis_start: Final synthesis started
    - complete: Research complete (includes full response)
    - error: Error occurred
    
    Args:
        request: Confirmed execution request with sub-tasks.
        user_id: Authenticated user ID (injected).
        
    Returns:
        EventSourceResponse with SSE stream.
        
    Raises:
        HTTPException: 400 if no tasks provided.
    """
    from sse_starlette.sse import EventSourceResponse
    
    logger.info(
        "Starting streaming research: task_count=%s",
        len(request.sub_tasks),
    )
    
    if not request.sub_tasks:
        raise AppError(
            code=ErrorCode.BAD_REQUEST,
            message="At least one sub-task is required",
            status_code=400,
        )
    
    service = get_deep_research_service()
    
    async def event_generator():
        try:
            async for event in service.execute_plan_streaming(
                request=request,
                user_id=user_id,
            ):
                yield event
        except (RuntimeError, ValueError) as e:
            logger.error(
                "Streaming research failed: error_type=%s",
                type(e).__name__,
            )
            from data_base.sse_events import SSEEventType, ErrorData, format_sse_event
            yield format_sse_event(
                SSEEventType.ERROR,
                ErrorData(message="Streaming execution failed")
            )
    
    return EventSourceResponse(event_generator())


@router.post("/agentic/stream")
async def execute_agentic_benchmark_stream(
    request: AgenticBenchmarkStreamRequest,
    user_id: str = Depends(get_current_user_id),
):
    """Executes benchmark agentic flow for chat with SSE progress trace."""
    from sse_starlette.sse import EventSourceResponse

    logger.info(
        "Starting agentic benchmark stream",
    )

    service = get_agentic_chat_service()

    async def event_generator():
        async for event in service.execute_stream(request=request, user_id=user_id):
            yield event

    return EventSourceResponse(event_generator())
