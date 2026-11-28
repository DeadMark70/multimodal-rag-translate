"""FAISS persistence and dimension checks for model-specific document indexes."""

import json
from pathlib import Path

from langchain_core.embeddings import Embeddings

from core.runtime_config import get_runtime_provider_config


class EmbeddingMismatch(RuntimeError):
    def __init__(self):
        super().__init__(
            "Vector index embedding mismatch; please re-index documents for the active embedding model"
        )


class IndexEmbeddings(Embeddings):
    """Check actual vectors before LangChain hands them to the native index."""

    def __init__(self, embeddings, dimension):
        self.embeddings = embeddings
        self.dimension = dimension

    def _checked(self, vector):
        if len(vector) != self.dimension:
            raise EmbeddingMismatch()
        return vector

    def embed_query(self, text):
        return self._checked(self.embeddings.embed_query(text))

    async def aembed_query(self, text):
        return self._checked(await self.embeddings.aembed_query(text))

    def embed_documents(self, texts):
        return [
            self._checked(vector) for vector in self.embeddings.embed_documents(texts)
        ]

    async def aembed_documents(self, texts):
        return [
            self._checked(vector)
            for vector in await self.embeddings.aembed_documents(texts)
        ]


def _metadata(cfg, dimension):
    return {
        "provider": cfg.embedding_provider,
        "model": cfg.embedding_model,
        "dimension": dimension,
    }


def load_document_index(faiss_cls, path, embeddings):
    cfg = get_runtime_provider_config()
    dimension = None
    if cfg.embedding_provider == "openai_compatible":
        try:
            meta = json.loads(
                (Path(path) / "embedding_meta.json").read_text(encoding="utf-8")
            )
        except (OSError, ValueError) as exc:
            raise EmbeddingMismatch() from exc
        dimension = meta.get("dimension") if isinstance(meta, dict) else None
        if (
            type(dimension) is not int
            or dimension <= 0
            or meta != _metadata(cfg, dimension)
        ):
            raise EmbeddingMismatch()
    store = faiss_cls.load_local(
        path, embeddings, index_name="index", allow_dangerous_deserialization=True
    )
    if dimension is not None:
        if store.index.d != dimension:
            raise EmbeddingMismatch()
        store.embedding_function = IndexEmbeddings(embeddings, store.index.d)
    return store


def save_document_index(store, path):
    cfg = get_runtime_provider_config()
    store.save_local(path, index_name="index")
    if cfg.embedding_provider == "openai_compatible":
        meta = Path(path) / "embedding_meta.json"
        temp = meta.with_suffix(".tmp")
        temp.write_text(json.dumps(_metadata(cfg, store.index.d)), encoding="utf-8")
        temp.replace(meta)
        if not isinstance(store.embedding_function, IndexEmbeddings):
            store.embedding_function = IndexEmbeddings(
                store.embedding_function, store.index.d
            )
