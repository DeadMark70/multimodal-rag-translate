import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from core import llm_factory
from core.llm_response import final_answer_text
from core.structured_output import invoke_pydantic_structured
from data_base import vector_store_manager as vectors
from data_base.agentic_v10.subquery_pipeline_service import CoverageAuditResponse
from data_base.embedding_index import (
    EmbeddingMismatch,
    load_document_index,
    save_document_index,
)


@pytest.mark.asyncio
async def test_hybrid_chat_settings_reach_local_adapter(monkeypatch):
    monkeypatch.setenv("PRIVACY_DEPLOYMENT_MODE", "hybrid_local_chat")
    monkeypatch.setenv("LOCAL_LLM_MODEL", "qwen-test")
    llm_factory.clear_llm_cache()
    with (
        patch("langchain_openai.ChatOpenAI", autospec=True) as local,
        patch.object(llm_factory, "ChatGoogleGenerativeAI") as google,
    ):
        async for _ in llm_factory.chat_llm_settings():
            with llm_factory.llm_runtime_override(
                top_k=7, thinking_level="medium", max_output_tokens=240
            ):
                assert llm_factory.get_llm("planner") is local.return_value
            assert llm_factory.get_llm("visual_verification") is google.return_value
        assert llm_factory.get_llm("planner") is google.return_value
    kwargs = local.call_args.kwargs
    assert kwargs["model"] == "qwen-test" and kwargs["max_tokens"] == 240
    assert (
        not {
            "top_k",
            "thinking_budget",
            "thinking_level",
            "include_thoughts",
            "max_output_tokens",
        }
        & kwargs.keys()
    )
    assert kwargs["callbacks"][0].provider == "openai_compatible"
    llm_factory.clear_llm_cache()


@pytest.mark.asyncio
async def test_coverage_falls_back_to_validated_json_object():
    llm = MagicMock(spec=ChatOpenAI)
    llm.with_structured_output.return_value.ainvoke = AsyncMock(
        side_effect=ValueError("unsupported schema")
    )
    raw = AIMessage(
        content='<think>private\nreasoning</think>\n```json\n{"needs_drill_down":0,"answer":"done"}\n```'
    )
    llm.bind.return_value.ainvoke = AsyncMock(return_value=raw)
    parsed, returned = await invoke_pydantic_structured(
        llm, CoverageAuditResponse, ["query"], mode="auto"
    )
    assert parsed.answer == "done" and returned is raw
    assert "private" not in final_answer_text(raw)
    llm.bind.assert_called_once_with(response_format={"type": "json_object"})


@pytest.mark.asyncio
async def test_chat_scope_uses_separate_local_vision_model(monkeypatch):
    monkeypatch.setenv("PRIVACY_DEPLOYMENT_MODE", "local_ai_only")
    monkeypatch.setenv("LOCAL_VLM_MODEL", "vision-model")
    monkeypatch.setenv("LOCAL_LLM_MODEL", "text-model")
    llm_factory.clear_llm_cache()
    with patch("langchain_openai.ChatOpenAI", autospec=True) as local:
        async for _ in llm_factory.chat_llm_settings():
            llm_factory.get_llm("visual_verification")
            assert local.call_args.kwargs["model"] == "vision-model"
            llm_factory.get_llm("rag_qa")
            assert local.call_args.kwargs["model"] == "text-model"
    llm_factory.clear_llm_cache()


@pytest.mark.asyncio
async def test_real_local_clients_serialize_chat_and_embedding_requests(monkeypatch):
    monkeypatch.setenv("PRIVACY_DEPLOYMENT_MODE", "local_ai_only")
    monkeypatch.setenv("LOCAL_LLM_MODEL", "qwen-test")
    monkeypatch.setenv("LOCAL_EMBEDDING_MODEL", "bge-m3:latest")
    monkeypatch.setattr(vectors, "global_embeddings_model", None)
    requests = []

    def respond(request):
        body = json.loads(request.content)
        requests.append((request.url.path, body))
        if request.url.path.endswith("/embeddings"):
            payload = {
                "object": "list",
                "model": body["model"],
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            }
        else:
            payload = {
                "id": "local-id",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "answer"},
                    }
                ],
            }
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(respond)
    async with httpx.AsyncClient(transport=transport) as client:
        with (
            patch(
                "langchain_openai.ChatOpenAI",
                side_effect=lambda **kw: ChatOpenAI(**kw, http_async_client=client),
            ),
            patch.object(
                vectors,
                "OpenAIEmbeddings",
                side_effect=lambda **kw: OpenAIEmbeddings(
                    **kw, http_async_client=client
                ),
            ),
        ):
            llm_factory.clear_llm_cache()
            assert (
                final_answer_text(await llm_factory.get_llm("rag_qa").ainvoke("hello"))
                == "answer"
            )
            await vectors.initialize_embeddings()
            assert not vectors.get_embeddings().check_embedding_ctx_length
            assert await vectors.get_embeddings().aembed_query(
                "some text"
            ) == pytest.approx([0.1, 0.2])
    llm_factory.clear_llm_cache()
    assert [p for p, _ in requests] == ["/v1/chat/completions", "/v1/embeddings"]
    assert requests[0][1]["model"] == "qwen-test"
    assert requests[1][1]["input"] == ["some text"]
    assert vectors.get_user_vector_store_path("user").endswith(
        "rag_index_local_bge-m3_latest"
    )


class TinyEmbeddings(Embeddings):
    dimension = 2

    def embed_query(self, text):
        return [1.0] * self.dimension

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


def test_local_faiss_checks_model_and_actual_dimension(monkeypatch, tmp_path):
    monkeypatch.setenv("PRIVACY_DEPLOYMENT_MODE", "local_ai_only")
    embeddings = TinyEmbeddings()
    store = FAISS.from_texts(["document"], embeddings)
    save_document_index(store, str(tmp_path))
    loaded = load_document_index(FAISS, str(tmp_path), embeddings)
    assert loaded.similarity_search("query")[0].page_content == "document"
    embeddings.dimension = 3
    with pytest.raises(EmbeddingMismatch, match="re-index"):
        loaded.similarity_search("query")
    monkeypatch.setenv("LOCAL_EMBEDDING_MODEL", "different")
    with pytest.raises(EmbeddingMismatch):
        load_document_index(FAISS, str(tmp_path), embeddings)


def test_deleting_document_also_removes_inactive_index_entries(monkeypatch, tmp_path):
    monkeypatch.setattr(vectors.upload_paths, "BASE_UPLOAD_FOLDER", str(tmp_path))
    embeddings = TinyEmbeddings()
    monkeypatch.setattr(vectors, "global_embeddings_model", embeddings)
    for mode in ("cloud", "local_ai_only"):
        monkeypatch.setenv("PRIVACY_DEPLOYMENT_MODE", mode)
        path = vectors.get_user_vector_store_path("user")
        store = FAISS.from_texts(
            ["remove me", "keep me"],
            embeddings,
            metadatas=[{"doc_id": "first"}, {"doc_id": "second"}],
        )
        save_document_index(store, path)
    assert vectors.delete_document_from_knowledge_base(
        "user", "first", all_indexes=True
    )
    for mode in ("cloud", "local_ai_only"):
        monkeypatch.setenv("PRIVACY_DEPLOYMENT_MODE", mode)
        store = load_document_index(
            FAISS, vectors.get_user_vector_store_path("user"), embeddings
        )
        assert [doc.page_content for doc in store.similarity_search("query")] == [
            "keep me"
        ]
