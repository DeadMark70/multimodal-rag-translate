"""Resolve AI providers independently of Supabase storage and authentication."""

from __future__ import annotations

import ipaddress
import math
import os
import re
import socket
from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel

PrivacyDeploymentMode = Literal["cloud", "hybrid_local_chat", "local_ai_only"]
LLMProviderType = Literal["google", "openai_compatible"]
ImageCaptionProviderType = Literal["google", "openai_compatible", "disabled"]
StructuredOutputMode = Literal["auto", "json_schema", "json_object", "prompt_only"]
StorageLocality = Literal["intranet", "cloud", "unconfigured"]
GOOGLE_CHAT_MODEL = "gemini-3.1-flash-lite"
GOOGLE_EMBEDDING_MODEL = "models/gemini-embedding-001"


class RuntimeInfoResponse(BaseModel):
    privacy_mode: PrivacyDeploymentMode
    chat_provider: LLMProviderType
    chat_model: str
    embedding_provider: LLMProviderType
    embedding_model: str
    ocr_mode: Literal["local_marker", "datalab"]
    image_caption_mode: ImageCaptionProviderType
    local_ai_verified: bool
    storage_locality: StorageLocality


@dataclass(frozen=True)
class RuntimeProviderConfig:
    privacy_mode: str
    chat_llm_provider: str
    chat_llm_model: str
    default_llm_provider: str
    default_llm_model: str
    embedding_provider: str
    embedding_model: str
    image_caption_provider: str
    local_vlm_model: str
    llm_base_url: str
    embedding_base_url: str
    llm_key: str = field(repr=False)
    embedding_key: str = field(repr=False)
    timeout: float
    structured_mode: str
    use_local_marker: bool
    storage_locality: StorageLocality


class ProviderDisabledError(RuntimeError):
    pass


_PRIVATE_RANGES = tuple(
    ipaddress.ip_network(net)
    for net in (
        "10.0.0.0/8",
        "172.16.0.0/12",
        "192.168.0.0/16",
        "fc00::/7",
    )
)


def _private_ip(ip) -> bool:
    return ip.is_loopback or any(ip in network for network in _PRIVATE_RANGES)


def detect_storage_locality(url: str | None) -> StorageLocality:
    if not url or not url.strip():
        return "unconfigured"
    try:
        parsed = urlsplit(url.strip())
        _ = parsed.port  # accessing the port validates its syntax and range
        host = (parsed.hostname or "").lower().rstrip(".")
        if (
            parsed.scheme not in ("http", "https")
            or not host
            or any(c.isspace() for c in host)
        ):
            return "unconfigured"
    except ValueError:
        return "unconfigured"
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        if (
            host == "host.docker.internal"
            or host.endswith(".local")
            or re.fullmatch(r"[a-z][a-z0-9-]*", host)
        ):
            return "intranet"
        return "cloud"
    return "intranet" if _private_ip(ip) else "cloud"


def _local_inference_endpoint(url: str) -> bool:
    locality = detect_storage_locality(url)
    if locality != "cloud":
        return locality == "intranet"
    # A company DNS name may point at an internal inference server.
    try:
        addresses = socket.getaddrinfo(
            urlsplit(url).hostname, None, type=socket.SOCK_STREAM
        )
        return bool(addresses) and all(
            _private_ip(ipaddress.ip_address(item[4][0])) for item in addresses
        )
    except (OSError, ValueError):
        return False


def get_runtime_provider_config() -> RuntimeProviderConfig:
    env = os.getenv
    mode = env("PRIVACY_DEPLOYMENT_MODE", "cloud").strip().lower()
    if mode == "airgapped_local":
        mode = "local_ai_only"
    strict = mode == "local_ai_only"
    local = "openai_compatible"
    chat = env("CHAT_LLM_PROVIDER", "").strip() or (
        local if mode != "cloud" else "google"
    )
    default = env("DEFAULT_LLM_PROVIDER", "").strip() or (local if strict else "google")
    embed = env("EMBEDDING_PROVIDER", "").strip() or (local if strict else "google")
    vlm = env("LOCAL_VLM_MODEL", "").strip()
    local_caption = local if vlm else "disabled"
    caption = env("IMAGE_CAPTION_PROVIDER", "").strip() or (
        local_caption if strict else "google"
    )
    model = env("LOCAL_LLM_MODEL", "qwen3:14b").strip()
    endpoint = "http://127.0.0.1:11434/v1"
    return RuntimeProviderConfig(
        privacy_mode=mode,
        chat_llm_provider=chat,
        chat_llm_model=(env("CHAT_LLM_MODEL", "").strip() or model)
        if chat == local
        else GOOGLE_CHAT_MODEL,
        default_llm_provider=default,
        default_llm_model=env("DEFAULT_LLM_MODEL", "").strip() or model,
        embedding_provider=embed,
        embedding_model=env("LOCAL_EMBEDDING_MODEL", "bge-m3").strip()
        if embed == local
        else GOOGLE_EMBEDDING_MODEL,
        image_caption_provider=caption,
        local_vlm_model=vlm,
        llm_base_url=env("LOCAL_LLM_BASE_URL", endpoint).strip(),
        embedding_base_url=env("LOCAL_EMBEDDING_BASE_URL", endpoint).strip(),
        llm_key=env("LOCAL_LLM_API_KEY") or "local-no-key-required",
        embedding_key=env("LOCAL_EMBEDDING_API_KEY") or "local-no-key-required",
        timeout=float(env("LOCAL_LLM_TIMEOUT_SECONDS", "120")),
        structured_mode=env("LOCAL_LLM_STRUCTURED_OUTPUT_MODE", "auto").strip(),
        use_local_marker=env("USE_LOCAL_MARKER", "true").strip().lower()
        in ("true", "1", "yes"),
        storage_locality=detect_storage_locality(env("SUPABASE_URL")),
    )


def validate_runtime_privacy_policy(cfg: RuntimeProviderConfig) -> None:
    if cfg.privacy_mode not in ("cloud", "hybrid_local_chat", "local_ai_only"):
        raise RuntimeError("Invalid PRIVACY_DEPLOYMENT_MODE")
    if cfg.structured_mode not in ("auto", "json_schema", "json_object", "prompt_only"):
        raise RuntimeError("Invalid LOCAL_LLM_STRUCTURED_OUTPUT_MODE")
    if not math.isfinite(cfg.timeout) or cfg.timeout <= 0:
        raise RuntimeError("Invalid LOCAL_LLM_TIMEOUT_SECONDS")
    violations = []
    for provider, name, url, capability in (
        (cfg.chat_llm_provider, cfg.chat_llm_model, cfg.llm_base_url, "chat"),
        (cfg.default_llm_provider, cfg.default_llm_model, cfg.llm_base_url, "default"),
        (
            cfg.embedding_provider,
            cfg.embedding_model,
            cfg.embedding_base_url,
            "embedding",
        ),
        (
            cfg.image_caption_provider,
            cfg.local_vlm_model,
            cfg.llm_base_url,
            "image caption",
        ),
    ):
        if capability == "image caption" and provider == "disabled":
            continue
        if provider == "google" and cfg.privacy_mode != "local_ai_only":
            if capability == "chat" and cfg.privacy_mode == "hybrid_local_chat":
                violations.append("hybrid_local_chat requires a local chat provider")
            continue
        if provider != "openai_compatible" or not name:
            violations.append(f"invalid {capability} provider or model")
        elif not _local_inference_endpoint(url):
            violations.append(
                f"local {capability} requires an intranet HTTP(S) endpoint"
            )
    if cfg.privacy_mode == "local_ai_only" and not cfg.use_local_marker:
        violations.append("requires USE_LOCAL_MARKER=true")
    if violations:
        raise RuntimeError(
            f"{cfg.privacy_mode} policy violation: " + ", ".join(violations)
        )


def requires_google_api_key(cfg: RuntimeProviderConfig) -> bool:
    return "google" in (
        cfg.chat_llm_provider,
        cfg.default_llm_provider,
        cfg.embedding_provider,
        cfg.image_caption_provider,
    )


def resolve_provider_for_purpose(
    purpose: str, *, chat_request: bool, config: RuntimeProviderConfig
):
    if purpose in ("image_caption", "visual_verification"):
        if config.image_caption_provider == "disabled":
            raise ProviderDisabledError(
                "Visual verification disabled in current privacy mode"
            )
        return (
            config.image_caption_provider,
            config.local_vlm_model
            if config.image_caption_provider != "google"
            else None,
        )
    if chat_request:
        return (
            config.chat_llm_provider,
            config.chat_llm_model if config.chat_llm_provider != "google" else None,
        )
    return (
        config.default_llm_provider,
        config.default_llm_model if config.default_llm_provider != "google" else None,
    )


def get_local_embedding_index_slug(model: str) -> str:
    return re.sub(r"[^a-z0-9_-]+", "_", model.lower()).strip("_")[:96] or "model"


def _public_model(model: str) -> str:
    # Model IDs may also be local filesystem paths or URLs in some servers.
    if (
        model.startswith(("/", ".", "~"))
        or "\\" in model
        or "://" in model
        or re.match(r"^[A-Za-z]:", model)
    ):
        return "local-model"
    return model


def get_public_runtime_profile(cfg: RuntimeProviderConfig) -> RuntimeInfoResponse:
    validate_runtime_privacy_policy(cfg)
    return RuntimeInfoResponse(
        privacy_mode=cfg.privacy_mode,
        chat_provider=cfg.chat_llm_provider,
        chat_model=_public_model(cfg.chat_llm_model),
        embedding_provider=cfg.embedding_provider,
        embedding_model=_public_model(cfg.embedding_model),
        image_caption_mode=cfg.image_caption_provider,
        ocr_mode="local_marker" if cfg.use_local_marker else "datalab",
        local_ai_verified=cfg.privacy_mode == "local_ai_only",
        storage_locality=cfg.storage_locality,
    )
