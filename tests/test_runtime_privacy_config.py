from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.auth import get_current_user_id
from core.runtime_config import (
    detect_storage_locality,
    get_public_runtime_profile,
    get_runtime_provider_config,
    requires_google_api_key,
    validate_runtime_privacy_policy,
)


@pytest.mark.parametrize(
    "url,expected",
    [
        (None, "unconfigured"),
        (" ", "unconfigured"),
        ("http://[", "unconfigured"),
        ("http://localhost:bad", "unconfigured"),
        ("https://project.supabase.co", "cloud"),
        ("http://127.0.0.1:54321", "intranet"),
        ("http://host.docker.internal:54321", "intranet"),
        ("http://192.168.1.10:8000", "intranet"),
        ("http://[::1]", "intranet"),
        ("http://kong", "intranet"),
        ("http://db.local", "intranet"),
        ("http://172.32.0.1", "cloud"),
    ],
)
def test_storage_locality(url, expected):
    assert detect_storage_locality(url) == expected


@pytest.mark.parametrize(
    "mode,chat,default,verified",
    [
        ("cloud", "google", "google", False),
        ("hybrid_local_chat", "openai_compatible", "google", False),
        ("local_ai_only", "openai_compatible", "openai_compatible", True),
        ("airgapped_local", "openai_compatible", "openai_compatible", True),
    ],
)
def test_mode_defaults(monkeypatch, mode, chat, default, verified):
    monkeypatch.setenv("PRIVACY_DEPLOYMENT_MODE", mode)
    monkeypatch.setenv("USE_LOCAL_MARKER", "true")
    cfg = get_runtime_provider_config()
    profile = get_public_runtime_profile(cfg)
    assert profile.chat_provider == chat
    assert profile.embedding_provider == cfg.default_llm_provider == default
    assert profile.local_ai_verified is verified
    assert requires_google_api_key(cfg) is (not verified)
    if verified:
        assert profile.privacy_mode == "local_ai_only"


@pytest.mark.parametrize(
    "setting,value",
    [
        ("CHAT_LLM_PROVIDER", "google"),
        ("DEFAULT_LLM_PROVIDER", "google"),
        ("EMBEDDING_PROVIDER", "google"),
        ("IMAGE_CAPTION_PROVIDER", "google"),
        ("USE_LOCAL_MARKER", "false"),
        ("LOCAL_EMBEDDING_BASE_URL", ""),
        ("LOCAL_LLM_BASE_URL", "https://8.8.8.8/v1"),
        ("LOCAL_LLM_MODEL", ""),
    ],
)
def test_invalid_local_policy(monkeypatch, setting, value):
    monkeypatch.setenv("PRIVACY_DEPLOYMENT_MODE", "local_ai_only")
    monkeypatch.setenv("USE_LOCAL_MARKER", "true")
    monkeypatch.setenv(setting, value)
    with pytest.raises(RuntimeError):
        validate_runtime_privacy_policy(get_runtime_provider_config())


@pytest.mark.asyncio
async def test_live_startup_rejects_invalid_policy_before_database(monkeypatch):
    from core.app_factory import app_lifespan

    monkeypatch.setenv("TEST_MODE", "false")
    monkeypatch.setenv("USE_FAKE_PROVIDERS", "false")
    monkeypatch.setenv("PRIVACY_DEPLOYMENT_MODE", "local_ai_only")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "google")
    monkeypatch.setenv("USE_LOCAL_MARKER", "false")
    with pytest.raises(RuntimeError, match="embedding.*USE_LOCAL_MARKER"):
        async with app_lifespan(FastAPI()):
            pytest.fail("invalid configuration reached readiness")


def test_runtime_info_authentication_and_public_fields(monkeypatch):
    from core.app_factory import _register_error_handlers
    from data_base.router import router

    monkeypatch.setenv("PRIVACY_DEPLOYMENT_MODE", "local_ai_only")
    monkeypatch.setenv("USE_LOCAL_MARKER", "true")
    monkeypatch.setenv("LOCAL_LLM_MODEL", "C:/private/weights")
    monkeypatch.setenv("LOCAL_LLM_API_KEY", "sensitive-test-value")
    monkeypatch.setenv("SUPABASE_URL", "https://project.supabase.co")
    app = FastAPI()
    _register_error_handlers(app)
    app.include_router(router, prefix="/rag")
    with TestClient(app) as client:
        assert client.get("/rag/runtime-info").status_code in (401, 403)
        app.dependency_overrides[get_current_user_id] = lambda: "user"
        response = client.get("/rag/runtime-info")
    assert response.status_code == 200
    assert response.json() == {
        "privacy_mode": "local_ai_only",
        "chat_provider": "openai_compatible",
        "chat_model": "local-model",
        "embedding_provider": "openai_compatible",
        "embedding_model": "bge-m3",
        "ocr_mode": "local_marker",
        "image_caption_mode": "disabled",
        "local_ai_verified": True,
        "storage_locality": "cloud",
    }


@pytest.mark.asyncio
async def test_local_pdf_processing_without_vlm(monkeypatch, tmp_path):
    from multimodal_rag.structure_analyzer import StructureAnalyzer
    from pdfserviceMD import PDF_OCR_services, indexing_tasks, local_marker_service

    monkeypatch.setenv("PRIVACY_DEPLOYMENT_MODE", "local_ai_only")
    monkeypatch.setenv("USE_LOCAL_MARKER", "true")
    assert PDF_OCR_services._is_local_marker_enabled()
    monkeypatch.setenv("USE_LOCAL_MARKER", "false")
    assert not PDF_OCR_services._is_local_marker_enabled()
    monkeypatch.setenv("USE_LOCAL_MARKER", "true")
    ocr = Mock(return_value="[[PAGE_1]]\nfirst\n\n[[PAGE_2]]\nsecond")
    monkeypatch.setattr(local_marker_service, "ocr_with_local_marker", ocr)
    cloud = Mock()
    result = StructureAnalyzer(cloud).extract_from_pdf(
        "paper.pdf", "user", str(uuid4()), str(tmp_path)
    )
    ocr.assert_called_once_with("paper.pdf")
    assert not cloud.mock_calls
    assert [chunk.content.strip() for chunk in result.text_chunks] == [
        "first",
        "second",
    ]
    extractor = Mock(
        side_effect=AssertionError("disabled caption must skip extraction")
    )
    monkeypatch.setattr(indexing_tasks, "extract_images_from_markdown", extractor)
    assert (
        await indexing_tasks.process_document_images(
            "user", "doc", "![chart](chart.png)", str(tmp_path), ""
        )
        == 0
    )
    extractor.assert_not_called()
