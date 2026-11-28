"""
FastAPI application factory and lifecycle wiring.

Keeps app assembly separate from route/business modules for easier maintenance.
"""

# Standard library
import asyncio
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

# Third-party
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from starlette.exceptions import HTTPException as StarletteHTTPException

from core.errors import (
    AppError,
    app_error_handler,
    http_exception_handler,
    unhandled_exception_handler,
    validation_exception_handler,
)
from core.health import health_router, set_readiness
from core.providers import configure_providers
from core.runtime_config import get_public_runtime_profile, get_runtime_provider_config
from core.request_audit import request_context_middleware

logger = logging.getLogger(__name__)

_DEFAULT_ORIGINS = [
    "http://localhost:5173",  # Vite dev server
    "http://127.0.0.1:5173",
    "http://localhost:4173",  # Vite preview
    "http://127.0.0.1:4173",
    "http://localhost:3000",  # React CRA
    "http://127.0.0.1:3000",
    "http://localhost",  # local docker/nginx on port 80
    "http://127.0.0.1",
]
_ALLOWED_METHODS = ["GET", "POST", "PUT", "DELETE", "OPTIONS", "PATCH"]
_EXPOSE_HEADERS = ["Content-Disposition", "X-Request-ID"]


def _is_true(name: str, default: str = "false") -> bool:
    """Parse boolean-like env vars."""
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


def _should_use_fake_providers() -> bool:
    """
    Decide whether startup should skip real provider warmups.

    Rules:
    - TEST_MODE=true -> always fake (test safety)
    - USE_FAKE_PROVIDERS=true -> fake
    """
    return _is_true("TEST_MODE") or _is_true("USE_FAKE_PROVIDERS")


def _load_environment() -> None:
    """Load environment variables from config.env."""
    project_root = os.path.dirname(os.path.dirname(__file__))
    dotenv_path = os.path.join(project_root, "config.env")
    load_dotenv(dotenv_path=dotenv_path)


def _configure_logging() -> None:
    """Configure application logging and key environment visibility."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    logger.info(
        "GOOGLE_API_KEY: %s",
        "Loaded" if os.getenv("GOOGLE_API_KEY") else "Not Found",
    )
    logger.info("HF_TOKEN: %s", "Loaded" if os.getenv("HF_TOKEN") else "Not Found")
    logger.info("TEST_MODE: %s", _is_true("TEST_MODE"))
    logger.info("USE_FAKE_PROVIDERS: %s", _should_use_fake_providers())


def _get_cors_origins() -> list[str]:
    """Return CORS origins from env or secure defaults."""
    raw_origins = os.getenv("CORS_ORIGINS", "")
    if raw_origins:
        origins = [origin.strip() for origin in raw_origins.split(",") if origin.strip()]
        if origins:
            logger.info("CORS: Using env origins: %s", origins)
            return origins
        logger.warning("CORS_ORIGINS is set but empty after parsing; using defaults")

    logger.info("CORS: Using development origins (set CORS_ORIGINS for production)")
    return list(_DEFAULT_ORIGINS)


def _configure_cors(app: FastAPI) -> None:
    """Attach CORS middleware."""
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_get_cors_origins(),
        allow_credentials=True,  # Required for JWT auth cookies
        allow_methods=list(_ALLOWED_METHODS),
        allow_headers=["*"],  # Allow Authorization header for JWT
        expose_headers=list(_EXPOSE_HEADERS),  # For file downloads
    )


def _register_error_handlers(app: FastAPI) -> None:
    """Register global exception handlers."""
    app.add_exception_handler(AppError, app_error_handler)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)


def _register_middlewares(app: FastAPI) -> None:
    """Register middleware components."""
    app.middleware("http")(request_context_middleware)


def _register_routers(app: FastAPI) -> None:
    """Register all API routers with existing prefixes."""
    from conversations.router import router as conversations_router
    from data_base.router import router as database_router
    from evaluation.router import router as evaluation_router
    from graph_rag.router import router as graph_router
    from image_service.router import router as image_router
    from multimodal_rag.router import router as multimodal_router
    from pdfserviceMD.router import router as pdfmd_router
    from stats.router import router as stats_router

    app.include_router(health_router)
    app.include_router(pdfmd_router, prefix="/pdfmd", tags=["PDF OCR & Translation"])
    app.include_router(database_router, prefix="/rag", tags=["RAG Question Answering"])
    app.include_router(image_router, prefix="/imagemd", tags=["Image Translation"])
    app.include_router(
        multimodal_router, prefix="/multimodal", tags=["Multimodal Research"]
    )
    app.include_router(stats_router, prefix="/stats", tags=["Dashboard Statistics"])
    app.include_router(graph_router, prefix="/graph", tags=["Knowledge Graph"])
    app.include_router(evaluation_router, prefix="/api/evaluation", tags=["Evaluation"])
    app.include_router(
        conversations_router, prefix="/api/conversations", tags=["Conversations"]
    )


def _ensure_base_directories() -> None:
    """Ensure required runtime directories exist."""
    os.makedirs("uploads", exist_ok=True)
    os.makedirs("output/imgs", exist_ok=True)
    logger.info("Base directories verified")


def _initialize_external_clients(app: FastAPI) -> None:
    """Initialize external clients needed by API routes."""
    from supabase_client import init_supabase

    client = init_supabase()
    app.state.supabase = client
    if client:
        logger.info("Supabase client ready")
    else:
        logger.error("Critical dependency initialization failed")
        raise RuntimeError("Critical dependency initialization failed")


async def _initialize_rag_components() -> None:
    """Initialize embedding and LLM resources used by RAG services."""
    if _should_use_fake_providers():
        logger.info("Skipping RAG startup warmup in fake/test mode")
        return

    from data_base.router import on_startup_rag_init

    logger.info("Initializing RAG components...")
    await on_startup_rag_init()


async def _warm_up_pdf_ocr() -> None:
    """Pre-load PDF OCR model on GPU."""
    if _should_use_fake_providers():
        logger.info("Skipping PDF OCR warmup in fake/test mode")
        return

    from pdfserviceMD.PDF_OCR_services import initialize_predictor

    logger.info("Pre-loading PDF OCR model on GPU...")
    try:
        await run_in_threadpool(initialize_predictor)
    except Exception as exc:  # noqa: BLE001
        logger.error("PDF OCR initialization failed (non-fatal): %s", exc)


@asynccontextmanager
async def app_lifespan(app: FastAPI) -> AsyncIterator[None]:
    """FastAPI lifespan hook for startup initialization."""
    set_readiness(app, False)
    from evaluation.campaign_engine import get_campaign_engine
    from evaluation.db import init_db
    from evaluation.job_worker import get_evaluation_job_worker

    logger.info("=== Application Startup ===")
    if not _should_use_fake_providers():
        profile = get_public_runtime_profile(get_runtime_provider_config())
        logger.info("AI runtime mode=%s chat=%s embeddings=%s local_ai_verified=%s",
                    profile.privacy_mode, profile.chat_provider, profile.embedding_provider, profile.local_ai_verified)
    _ensure_base_directories()
    _initialize_external_clients(app)
    await init_db()
    # Construct the production facade before inspecting the singleton worker.
    # CampaignEngine wires the real execution/RAGAS handlers into that worker;
    # without this call a clean process would skip startup recovery entirely.
    engine = get_campaign_engine()
    worker = get_evaluation_job_worker()
    # Embedded callers may use an isolated engine worker while the process
    # singleton remains unconfigured. Keep a reference so it can be drained
    # during recovery and stopped on shutdown, but do not eagerly start an
    # idle stop-when-idle worker before the first campaign is submitted.
    lifecycle_worker = worker
    engine_worker = getattr(engine, "_worker", None)
    if not worker.is_configured and engine_worker is not None and engine_worker.is_configured:
        lifecycle_worker = engine_worker
    worker_started = False
    if lifecycle_worker.is_configured:
        if lifecycle_worker is worker:
            await lifecycle_worker.start()
            worker_started = True
            # The durable worker owns startup recovery. Recovery before start
            # only enqueues wakeups, leaving recovered items unclaimed.
            await engine.recover_inflight_campaigns()
        else:
            # An injected/embedded engine starts its private worker when a
            # campaign is created. Recovery can drain it synchronously when
            # needed without creating an idle-loop race during app startup.
            await engine.recover_inflight_campaigns()
    from evaluation.analysis_cache import refresh_loop, stop_refreshes
    analysis_task = asyncio.create_task(refresh_loop(), name="evaluation-analysis-refresh")
    from evaluation.pricing import refresh_loop as price_refresh_loop
    price_task = None if _should_use_fake_providers() else asyncio.create_task(price_refresh_loop(), name="evaluation-price-refresh")
    try:
        await _initialize_rag_components()
        await _warm_up_pdf_ocr()
        set_readiness(app, True)
        logger.info("=== All components ready ===")
        yield
    finally:
        set_readiness(app, False)
        if worker_started:
            await lifecycle_worker.stop()
        elif lifecycle_worker is not worker and getattr(lifecycle_worker, "is_running", False):
            await lifecycle_worker.stop()
        analysis_task.cancel()
        if price_task is not None:
            price_task.cancel()
            await asyncio.gather(price_task, return_exceptions=True)
        await asyncio.gather(analysis_task, return_exceptions=True)
        await stop_refreshes()
        from evaluation.postgres import close_db
        await close_db()


async def read_root() -> dict[str, str]:
    """Health check endpoint."""
    return {"message": "Welcome to the PDF Translation & Per-User RAG QA API."}


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    _load_environment()
    _configure_logging()
    configure_providers(use_fake=_should_use_fake_providers())

    app = FastAPI(
        title="PDF Translation & RAG API",
        description="PDF OCR, Translation, and Multimodal RAG services",
        version="2.1.0",
        lifespan=app_lifespan,
    )
    set_readiness(app, False)
    _configure_cors(app)
    _register_middlewares(app)
    _register_error_handlers(app)
    _register_routers(app)
    app.add_api_route("/", read_root, methods=["GET"])
    return app
