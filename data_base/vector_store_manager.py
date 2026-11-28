"""Vector Store Manager.

Manages per-user FAISS vector stores for RAG indexing and retrieval.
Supports both traditional and semantic chunking methods.

Uses the configured Google or local embedding service for vector generation.

Architecture note:
- runtime embedding creation is centralized in this module
- other modules should obtain embeddings through `get_embeddings()`
- direct `google-genai` usage is reserved for control-plane modules only
"""
# Standard library
import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging
import os
from pathlib import Path
import pickle
import time
from typing import List, Optional, Literal

# Third-party
import httpcore
import httpx
try:
    from langchain_classic.retrievers import EnsembleRetriever
except ModuleNotFoundError:  # Backward compatibility for environments without langchain_classic
    from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

# Local application
from core import uploads as upload_paths
from core.runtime_config import get_local_embedding_index_slug, get_runtime_provider_config
from data_base.embedding_index import EmbeddingMismatch, load_document_index, save_document_index
from data_base.document_metadata import matches_document_id
from data_base.word_chunk_strategy import split_markdown
from multimodal_rag.schemas import ExtractedDocument

# Configure logging
logger = logging.getLogger(__name__)

# Embedding model (shared globally - API based, no local model to load)
global_embeddings_model: Optional[Embeddings] = None

# Chunking method type
ChunkingMethod = Literal["recursive", "semantic"]

_VECTOR_STORE_LOCKS: dict[str, asyncio.Lock] = {}
_VECTOR_STORE_LOCKS_GUARD = asyncio.Lock()
_MULTI_QUERY_MAX_WORKERS = 3


def _iter_exception_chain(exc: BaseException):
    """Yields the exception and its linked causes/contexts once each."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _is_rate_limit_error(exc: BaseException) -> bool:
    """Returns True when the exception chain indicates a quota/rate-limit error."""
    return any(
        "429" in str(item) or "RESOURCE_EXHAUSTED" in str(item)
        for item in _iter_exception_chain(exc)
    )


def _is_transient_transport_error(exc: BaseException) -> bool:
    """Returns True for retryable network/transport errors from embedding calls."""
    for item in _iter_exception_chain(exc):
        if isinstance(item, (httpx.TransportError, httpcore.HTTPError)):
            return True
        if isinstance(item, OSError) and getattr(item, "winerror", None) == 10035:
            return True
    return False


def get_user_vector_store_path(user_id: str) -> str:
    """
    Returns the path to user's RAG index folder.

    Args:
        user_id: User's ID.

    Returns:
        Path to user's rag_index folder.
    """
    cfg = get_runtime_provider_config()
    if cfg.embedding_provider == "google":
        return upload_paths.get_rag_index_dir(user_id)
    return os.path.join(upload_paths.get_user_upload_dir(user_id), "rag_index_local_" + get_local_embedding_index_slug(cfg.embedding_model))


async def initialize_embeddings(embedding_model_name: str = "models/gemini-embedding-001") -> None:
    """
    Initializes the configured embedding client.

    This should be called once during application startup.

    Args:
        embedding_model_name: Google Embedding model name.

    Raises:
        RuntimeError: If API key is not set or initialization fails.
    """
    global global_embeddings_model

    if global_embeddings_model is not None:
        logger.info("Embedding model already initialized")
        return

    cfg = get_runtime_provider_config()
    if cfg.embedding_provider == "openai_compatible":
        global_embeddings_model = OpenAIEmbeddings(
            model=cfg.embedding_model, base_url=cfg.embedding_base_url, api_key=cfg.embedding_key,
            check_embedding_ctx_length=False, request_timeout=cfg.timeout,
        )
        return

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY not set for embedding model")

    logger.info(f"Initializing Google Embedding: {embedding_model_name}")

    try:
        global_embeddings_model = GoogleGenerativeAIEmbeddings(
            model=embedding_model_name,
            google_api_key=api_key
        )
        logger.info("Google Embedding model ready (API mode)")
    except (RuntimeError, OSError, ValueError) as e:
        logger.error(f"Failed to initialize embedding model: {e}", exc_info=True)
        raise RuntimeError(f"Embedding model initialization failed: {e}")


def reset_embeddings_for_tests() -> None:
    global global_embeddings_model
    global_embeddings_model = None


def get_embeddings() -> Optional[Embeddings]:
    """
    Returns the global embeddings model.

    This is useful for modules that need access to the embedding model
    without triggering circular imports.

    Returns:
        The active embedding client, or None if not initialized.
    """
    return global_embeddings_model


async def _get_user_vector_store_lock(user_id: str) -> asyncio.Lock:
    """Return the per-user async lock that guards FAISS load/save mutations."""
    async with _VECTOR_STORE_LOCKS_GUARD:
        return _VECTOR_STORE_LOCKS.setdefault(user_id, asyncio.Lock())


async def _run_user_locked_vector_store_call(user_id: str, func, /, *args, **kwargs):
    """Run a synchronous FAISS/BM25 operation under the per-user async lock."""
    lock = await _get_user_vector_store_lock(user_id)
    async with lock:
        return await asyncio.to_thread(func, *args, **kwargs)


def _add_documents_with_retry(
    vector_db: FAISS,
    chunks: List[Document],
    max_retries: int = 3,
    base_delay: float = 30.0,
    transport_base_delay: float = 1.0,
) -> None:
    """
    Adds documents to FAISS with exponential backoff retry for rate limits.

    Handles 429 RESOURCE_EXHAUSTED errors from Gemini Embedding API
    by waiting and retrying with exponential backoff.

    Args:
        vector_db: FAISS vector store instance.
        chunks: List of documents to add.
        max_retries: Maximum retry attempts (default 3).
        base_delay: Initial delay in seconds (default 30).

    Raises:
        RuntimeError: If all retries exhausted.
    """
    for attempt in range(max_retries + 1):
        try:
            vector_db.add_documents(chunks)
            if attempt > 0:
                logger.info(f"Embedding succeeded on retry attempt {attempt}")
            return
        except Exception as e:
            if _is_rate_limit_error(e):
                if attempt < max_retries:
                    delay = base_delay * (2 ** attempt)  # 30, 60, 120 seconds
                    logger.warning(
                        f"Embedding rate limit hit (attempt {attempt + 1}/{max_retries + 1}). "
                        f"Waiting {delay:.0f}s before retry..."
                    )
                    time.sleep(delay)
                    continue

                logger.error(
                    f"Embedding failed after {max_retries + 1} attempts due to rate limits"
                )
                raise RuntimeError(
                    f"Embedding rate limit exceeded after {max_retries + 1} attempts"
                ) from e

            if _is_transient_transport_error(e):
                if attempt < max_retries:
                    delay = transport_base_delay * (2 ** attempt)
                    logger.warning(
                        f"Embedding transport error (attempt {attempt + 1}/{max_retries + 1}). "
                        f"Waiting {delay:.1f}s before retry..."
                    )
                    time.sleep(delay)
                    continue

                logger.error(
                    f"Embedding failed after {max_retries + 1} attempts due to transport errors"
                )
                raise RuntimeError(
                    f"Embedding transport error after {max_retries + 1} attempts"
                ) from e

            raise


def _create_faiss_with_retry(
    chunks: List[Document],
    embeddings: Embeddings,
    max_retries: int = 3,
    base_delay: float = 30.0,
    transport_base_delay: float = 1.0,
) -> FAISS:
    """
    Creates FAISS from documents with exponential backoff retry for rate limits.

    Args:
        chunks: List of documents to index.
        embeddings: Embedding model.
        max_retries: Maximum retry attempts.
        base_delay: Initial delay in seconds.

    Returns:
        FAISS vector store.

    Raises:
        RuntimeError: If all retries exhausted.
    """
    for attempt in range(max_retries + 1):
        try:
            vector_db = FAISS.from_documents(chunks, embeddings)
            if attempt > 0:
                logger.info(f"FAISS creation succeeded on retry attempt {attempt}")
            return vector_db
        except Exception as e:
            if _is_rate_limit_error(e):
                if attempt < max_retries:
                    delay = base_delay * (2 ** attempt)
                    logger.warning(
                        f"Embedding rate limit hit (attempt {attempt + 1}/{max_retries + 1}). "
                        f"Waiting {delay:.0f}s before retry..."
                    )
                    time.sleep(delay)
                    continue

                logger.error(
                    f"FAISS creation failed after {max_retries + 1} attempts"
                )
                raise RuntimeError(
                    f"Embedding rate limit exceeded after {max_retries + 1} attempts"
                ) from e

            if _is_transient_transport_error(e):
                if attempt < max_retries:
                    delay = transport_base_delay * (2 ** attempt)
                    logger.warning(
                        f"Embedding transport error (attempt {attempt + 1}/{max_retries + 1}). "
                        f"Waiting {delay:.1f}s before retry..."
                    )
                    time.sleep(delay)
                    continue

                logger.error(
                    f"FAISS creation failed after {max_retries + 1} attempts due to transport errors"
                )
                raise RuntimeError(
                    f"Embedding transport error after {max_retries + 1} attempts"
                ) from e

            raise

    # Should not reach here
    raise RuntimeError("Unexpected error in _create_faiss_with_retry")


def _persist_documents_to_user_index_sync(
    user_id: str,
    documents_to_add: List[Document],
    k_retriever: int = 3,
):
    """Synchronously append documents to a user's FAISS index and return a retriever."""
    global global_embeddings_model

    if global_embeddings_model is None:
        raise RuntimeError("Embedding model not initialized")

    user_index_path = get_user_vector_store_path(user_id)
    os.makedirs(user_index_path, exist_ok=True)

    vector_db = None
    faiss_file = os.path.join(user_index_path, "index.faiss")

    if os.path.exists(faiss_file):
        try:
            logger.info(f"Loading existing index for user {user_id}...")
            vector_db = load_document_index(FAISS, user_index_path, global_embeddings_model)
            _add_documents_with_retry(vector_db, documents_to_add)
        except EmbeddingMismatch:
            raise
        except (RuntimeError, OSError, pickle.UnpicklingError) as e:
            logger.warning(f"Error loading existing index: {e}, creating new one")
            vector_db = None

    if vector_db is None:
        logger.info(f"Creating new index for user {user_id}...")
        vector_db = _create_faiss_with_retry(documents_to_add, global_embeddings_model)

    try:
        save_document_index(vector_db, user_index_path)
        logger.info(f"Index saved to {user_index_path}")
    except (OSError, IOError) as e:
        logger.warning(f"Could not save FAISS index: {e}")

    return vector_db.as_retriever(search_type="similarity", search_kwargs={"k": k_retriever})


def _persist_hierarchical_index_sync(
    user_id: str,
    parents: List[Document],
    children: List[Document],
) -> int:
    """Synchronously persist parent metadata and child FAISS chunks under one lock."""
    global global_embeddings_model

    if global_embeddings_model is None:
        raise RuntimeError("Embedding model not initialized")

    from data_base.parent_child_store import ParentDocumentStore

    parent_store = ParentDocumentStore(user_id)
    parent_store.add_parents(parents)

    user_index_path = get_user_vector_store_path(user_id)
    os.makedirs(user_index_path, exist_ok=True)

    vector_db = None
    faiss_file = os.path.join(user_index_path, "index.faiss")
    if os.path.exists(faiss_file):
        try:
            vector_db = load_document_index(FAISS, user_index_path, global_embeddings_model)
            _add_documents_with_retry(vector_db, children)
        except EmbeddingMismatch:
            raise
        except (RuntimeError, OSError, pickle.UnpicklingError) as e:
            logger.warning(f"Error loading existing index: {e}")
            vector_db = None

    if vector_db is None:
        vector_db = _create_faiss_with_retry(children, global_embeddings_model)

    try:
        save_document_index(vector_db, user_index_path)
        logger.info(f"Indexed {len(children)} child chunks with hierarchical structure")
    except (OSError, IOError) as e:
        logger.warning(f"Could not save FAISS index: {e}")

    return len(children)


def _invoke_retriever_queries_sync(retriever, queries: List[str]) -> List[List[Document]]:
    """Run one or more synchronous retriever queries with bounded worker concurrency."""
    if not queries:
        return []
    if len(queries) == 1:
        return [retriever.invoke(queries[0])]

    worker_count = min(len(queries), _MULTI_QUERY_MAX_WORKERS)
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        return list(executor.map(retriever.invoke, queries))


async def get_user_retriever_async(
    user_id: str,
    k: int = 3,
    plain_mode: bool = False,
):
    """Build a request-local retriever without blocking the event loop."""
    return await _run_user_locked_vector_store_call(
        user_id,
        get_user_retriever,
        user_id,
        k,
        plain_mode=plain_mode,
    )


async def invoke_retriever_queries_async(retriever, queries: List[str]) -> List[List[Document]]:
    """Execute retriever queries off the event loop."""
    return await asyncio.to_thread(_invoke_retriever_queries_sync, retriever, queries)


async def add_visual_summaries_to_knowledge_base_async(
    user_id: str,
    doc_id: str,
    elements: List,
) -> int:
    """Append visual summaries to FAISS without blocking the event loop."""
    return await _run_user_locked_vector_store_call(
        user_id,
        add_visual_summaries_to_knowledge_base,
        user_id,
        doc_id,
        elements,
    )


async def delete_document_from_knowledge_base_async(user_id: str, doc_id: str, *, all_indexes: bool = False) -> bool:
    """Delete document vectors without blocking the event loop."""
    return await _run_user_locked_vector_store_call(
        user_id,
        delete_document_from_knowledge_base,
        user_id,
        doc_id,
        all_indexes=all_indexes,
    )


def index_extracted_document(user_id: str, doc: ExtractedDocument) -> None:
    """
    Indexes an ExtractedDocument (from multimodal extraction) into FAISS.

    Indexes both text chunks and visual element summaries.

    Args:
        user_id: User's ID.
        doc: ExtractedDocument from structure analyzer.

    Raises:
        ValueError: If embedding model not initialized.
    """
    global global_embeddings_model

    if global_embeddings_model is None:
        raise ValueError("Embedding model not initialized")

    documents_to_add: List[Document] = []
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)

    # Step A1: Process text chunks
    for chunk in doc.text_chunks:
        if not chunk.content or not chunk.content.strip():
            continue

        splits = text_splitter.split_text(chunk.content)
        for i, split_text in enumerate(splits):
            if not split_text.strip():
                continue
            documents_to_add.append(Document(
                page_content=split_text,
                metadata={
                    "source": "text",
                    "doc_id": str(doc.doc_id),
                    "page": chunk.page_number,
                    "chunk_id": f"{chunk.chunk_id}_{i}"
                }
            ))

    logger.info(f"Prepared {len(documents_to_add)} text chunks for indexing")

    # Step A2: Process visual elements
    visual_count = 0
    for element in doc.visual_elements:
        if not element.summary or not element.summary.strip():
            continue
        if "Error" in element.summary:
            continue

        documents_to_add.append(Document(
            page_content=element.summary,
            metadata={
                "source": "image",
                "doc_id": str(doc.doc_id),
                "type": element.type.value,
                "page": element.page_number,
                "image_path": element.image_path,
                "bbox": str(element.bbox)
            }
        ))
        visual_count += 1

    logger.info(f"Prepared {visual_count} visual element summaries for indexing")

    if not documents_to_add:
        logger.warning("No documents to add, skipping indexing")
        return

    # Step B: Write to FAISS
    user_index_path = get_user_vector_store_path(user_id)
    os.makedirs(user_index_path, exist_ok=True)

    try:
        vector_db = None
        faiss_file = os.path.join(user_index_path, "index.faiss")

        if os.path.exists(faiss_file):
            logger.info(f"Loading existing index for user {user_id}...")
            vector_db = load_document_index(FAISS, user_index_path, global_embeddings_model)
            vector_db.add_documents(documents_to_add)
        else:
            logger.info(f"Creating new index for user {user_id}...")
            vector_db = FAISS.from_documents(documents_to_add, global_embeddings_model)

        save_document_index(vector_db, user_index_path)
        logger.info(f"Successfully indexed {len(documents_to_add)} documents")

    except EmbeddingMismatch:
        raise
    except (RuntimeError, OSError, pickle.PicklingError, ValueError) as e:
        logger.error(f"Indexing error: {e}", exc_info=True)


def add_visual_summaries_to_knowledge_base(
    user_id: str,
    doc_id: str,
    elements: List,
) -> int:
    """
    Adds visual element summaries to user's knowledge base.

    This function is called after ImageSummarizer has generated summaries
    for visual elements extracted from a document.

    Args:
        user_id: User's ID.
        doc_id: Document UUID.
        elements: List of VisualElement objects with summaries.

    Returns:
        Number of visual summaries indexed.

    Raises:
        ValueError: If embedding model not initialized.
    """
    global global_embeddings_model

    if global_embeddings_model is None:
        raise ValueError("Embedding model not initialized")

    # Filter elements with valid summaries
    documents_to_add: List[Document] = []
    for element in elements:
        if not element.summary or not element.summary.strip():
            continue
        if "Error" in element.summary or "錯誤" in element.summary:
            continue

        documents_to_add.append(Document(
            page_content=element.summary,
            metadata={
                "source": "image",
                "type": element.type.value if hasattr(element.type, 'value') else str(element.type),
                "doc_id": doc_id,
                "page": element.page_number,
                "image_path": element.image_path,
                "context": element.context_text or "",
                "figure_ref": element.figure_reference or "",
                "asset_id": element.asset_id or "",
                "chunk_id": (
                    f"graph:asset:{element.asset_id}" if element.asset_id else ""
                ),
            }
        ))

    if not documents_to_add:
        logger.info("No visual summaries to index")
        return 0

    logger.info(f"Indexing {len(documents_to_add)} visual summaries for user {user_id}")

    # Add to existing FAISS index
    user_index_path = get_user_vector_store_path(user_id)
    os.makedirs(user_index_path, exist_ok=True)

    try:
        faiss_file = os.path.join(user_index_path, "index.faiss")

        if os.path.exists(faiss_file):
            # Append to existing index
            vector_db = load_document_index(FAISS, user_index_path, global_embeddings_model)
            _add_documents_with_retry(vector_db, documents_to_add)
        else:
            # Create new index
            logger.info(f"Creating new index for user {user_id}")
            vector_db = _create_faiss_with_retry(documents_to_add, global_embeddings_model)

        save_document_index(vector_db, user_index_path)
        logger.info(f"Successfully indexed {len(documents_to_add)} visual summaries")
        return len(documents_to_add)

    except EmbeddingMismatch:
        raise
    except (
        RuntimeError,
        OSError,
        pickle.PicklingError,
        pickle.UnpicklingError,
        ValueError,
    ) as e:
        logger.error(f"Visual summary indexing error: {e}", exc_info=True)
        raise RuntimeError(f"Visual summary indexing failed: {e}") from e

def get_user_retriever(user_id: str, k: int = 3, plain_mode: bool = False):
    """
    Gets a retriever for a specific user.

    Default mode combines Vector Search (FAISS) with Keyword Search (BM25).
    Plain mode returns only FAISS retriever.

    Args:
        user_id: User's ID.
        k: Number of documents to retrieve.

    Returns:
        Retriever or None if index doesn't exist.
    """
    global global_embeddings_model

    if global_embeddings_model is None:
        logger.warning("Embedding model not initialized")
        return None

    user_index_path = get_user_vector_store_path(user_id)
    faiss_file = os.path.join(user_index_path, "index.faiss")

    if not os.path.exists(faiss_file):
        return None

    try:
        # 1. Load FAISS (vector search)
        vector_db = load_document_index(FAISS, user_index_path, global_embeddings_model)
        faiss_retriever = vector_db.as_retriever(search_kwargs={"k": k})

        if plain_mode:
            logger.debug(f"Loaded plain FAISS retriever for user {user_id}")
            return faiss_retriever

        # 2. Build BM25 (keyword search)
        documents = list(vector_db.docstore._dict.values())
        if not documents:
            return faiss_retriever

        bm25_retriever = BM25Retriever.from_documents(documents)
        bm25_retriever.k = k

        # 3. Build ensemble retriever
        ensemble_retriever = EnsembleRetriever(
            retrievers=[faiss_retriever, bm25_retriever],
            weights=[0.5, 0.5]
        )

        logger.debug(f"Loaded hybrid retriever for user {user_id}")
        return ensemble_retriever

    except EmbeddingMismatch:
        raise
    except (RuntimeError, OSError, pickle.UnpicklingError) as e:
        logger.error(f"Error loading user {user_id} index: {e}", exc_info=True)
        return None


def load_user_vector_documents(user_id: str) -> List[Document]:
    """Lazily load persisted FAISS documents for graph anchor resolution."""
    if global_embeddings_model is None:
        raise RuntimeError("Embedding model not initialized")

    user_index_path = get_user_vector_store_path(user_id)
    if not os.path.exists(os.path.join(user_index_path, "index.faiss")):
        return []

    vector_db = load_document_index(FAISS, user_index_path, global_embeddings_model)
    return list(vector_db.docstore._dict.values())


async def load_user_vector_documents_async(user_id: str) -> List[Document]:
    """Load one user's persisted chunks under the same FAISS lock as retrieval."""
    return await _run_user_locked_vector_store_call(
        user_id,
        load_user_vector_documents,
        user_id,
    )


async def add_markdown_to_knowledge_base(
    user_id: str,
    markdown_text: str,
    pdf_title: str,
    doc_id: str,
    k_retriever: int = 3,
    chunking_method: ChunkingMethod = "recursive",
    enable_context_enrichment: bool = False,
):
    """
    Adds a document to a user's knowledge base.

    Supports both traditional recursive chunking and semantic chunking.

    Args:
        user_id: User's ID.
        markdown_text: Markdown content to index.
        pdf_title: Title of the source PDF.
        doc_id: Document ID.
        k_retriever: Number of documents for retriever.
        chunking_method: "recursive" (default) or "semantic".
        enable_context_enrichment: If True, enrich chunks with LLM-generated context.

    Returns:
        Retriever for the updated index.

    Raises:
        RuntimeError: If embedding model not initialized.
    """
    global global_embeddings_model

    if global_embeddings_model is None:
        raise RuntimeError("Embedding model not initialized")

    # 1. Split document using the specified method
    if chunking_method == "semantic":
        logger.info(f"User {user_id}: Using semantic chunking")
        chunks = await split_markdown(
            markdown_text,
            pdf_title,
            doc_id,
            chunking_method="semantic",
            embeddings=global_embeddings_model,
        )
    else:
        chunks = await split_markdown(
            markdown_text,
            pdf_title,
            doc_id,
            chunk_size=800,
            overlap=150,
            chunking_method="recursive",
        )

    logger.info(f"User {user_id}: Document split into {len(chunks)} chunks using {chunking_method}")

    # 2. Optional: Enrich chunks with context
    if enable_context_enrichment and chunks:
        try:
            from data_base.context_enricher import enrich_documents_with_context
            chunks = await enrich_documents_with_context(
                documents=chunks,
                document_title=pdf_title,
                max_concurrent=3,
                enabled=True,
            )
            logger.info(f"User {user_id}: Context enrichment completed")
        except ImportError:
            logger.warning("Context enricher not available, skipping enrichment")
        except (RuntimeError, ValueError) as e:
            logger.warning(f"Context enrichment failed (non-fatal): {e}")

    return await _run_user_locked_vector_store_call(
        user_id,
        _persist_documents_to_user_index_sync,
        user_id,
        chunks,
        k_retriever,
    )


def delete_document_from_knowledge_base(user_id: str, doc_id: str, *, all_indexes: bool = False) -> bool:
    """
    Deletes all vectors for a specific document from user's FAISS index.

    Also cleans up parent document store if using hierarchical indexing.

    Args:
        user_id: User's ID.
        doc_id: Document ID to delete.

    Returns:
        True if deletion successful, False otherwise.
    """
    global global_embeddings_model

    if all_indexes:
        root = Path(upload_paths.get_user_upload_dir(user_id))
        paths = [root / "rag_index", *root.glob("rag_index_local_*")]
    else:
        paths = [Path(get_user_vector_store_path(user_id))]

    try:
        deleted = False
        for path in paths:
            if not (path / "index.faiss").is_file():
                continue
            # Deleting by document ID never embeds text. Preserve each index's model metadata.
            vector_db = FAISS.load_local(str(path), global_embeddings_model, index_name="index",
                                         allow_dangerous_deserialization=True)
            ids = [key for key, doc in vector_db.docstore._dict.items() if matches_document_id(doc.metadata, doc_id)]
            if ids:
                vector_db.delete(ids)
                vector_db.save_local(str(path), index_name="index")
                deleted = True

        # 4. Clean up parent store if exists
        try:
            from data_base.parent_child_store import ParentDocumentStore
            parent_store = ParentDocumentStore(user_id)
            deleted_parents = parent_store.delete_by_doc_id(doc_id)
            if deleted_parents > 0:
                logger.info(f"Deleted {deleted_parents} parent documents")
        except ImportError:
            pass  # Parent store not available
        except (IOError, KeyError, RuntimeError) as e:
            logger.warning(f"Parent store cleanup failed (non-fatal): {e}")

        return deleted

    except EmbeddingMismatch:
        raise
    except (OSError, ValueError, RuntimeError) as e:
        logger.error(f"Delete error: {e}", exc_info=True)
        return False


def get_user_parent_child_retriever(
    user_id: str,
    k: int = 6,
    return_parents: bool = True,
):
    """
    Gets a retriever that uses parent-child indexing.

    Retrieves child chunks for precision, but returns parent chunks for context.

    Args:
        user_id: User's ID.
        k: Number of child documents to retrieve.
        return_parents: If True, returns parent documents instead of children.

    Returns:
        A callable retriever function, or None if index doesn't exist.
    """
    global global_embeddings_model

    if global_embeddings_model is None:
        logger.warning("Embedding model not initialized")
        return None

    user_index_path = get_user_vector_store_path(user_id)
    faiss_file = os.path.join(user_index_path, "index.faiss")

    if not os.path.exists(faiss_file):
        return None

    try:
        # Load FAISS
        vector_db = load_document_index(FAISS, user_index_path, global_embeddings_model)
        base_retriever = vector_db.as_retriever(search_kwargs={"k": k})

        if not return_parents:
            return base_retriever

        # Create wrapper that fetches parents
        from data_base.parent_child_store import ParentDocumentStore
        parent_store = ParentDocumentStore(user_id)

        class ParentChildRetriever:
            """Retriever that returns parent documents for child matches."""

            def __init__(self, child_retriever, parent_store):
                self._child_retriever = child_retriever
                self._parent_store = parent_store

            def invoke(self, query: str) -> List[Document]:
                """Retrieves parent documents for matching children."""
                children = self._child_retriever.invoke(query)
                return self._parent_store.get_parents_for_children(children)

            async def ainvoke(self, query: str) -> List[Document]:
                """Async version of invoke."""
                # FAISS retriever invoke is sync, so we just call it
                return self.invoke(query)

        return ParentChildRetriever(base_retriever, parent_store)

    except ImportError:
        logger.warning("Parent store not available, using standard retriever")
        return vector_db.as_retriever(search_kwargs={"k": k})
    except EmbeddingMismatch:
        raise
    except Exception as e:
        logger.error(f"Error creating parent-child retriever: {e}", exc_info=True)
        return None


async def add_markdown_with_hierarchical_indexing(
    user_id: str,
    markdown_text: str,
    pdf_title: str,
    doc_id: str,
    parent_chunk_size: int = 2000,
    child_chunk_size: int = 400,
    enable_proposition_indexing: bool = False,
):
    """
    Adds a document with parent-child hierarchical indexing.

    Creates larger parent chunks for context and smaller child chunks
    for precise matching. Optionally decomposes into atomic propositions.

    Args:
        user_id: User's ID.
        markdown_text: Markdown content to index.
        pdf_title: Title of the source PDF.
        doc_id: Document ID.
        parent_chunk_size: Target size for parent chunks.
        child_chunk_size: Target size for child chunks.
        enable_proposition_indexing: If True, decompose into atomic propositions.

    Returns:
        Number of child chunks indexed.

    Raises:
        RuntimeError: If embedding model not initialized.
    """
    global global_embeddings_model

    if global_embeddings_model is None:
        raise RuntimeError("Embedding model not initialized")

    # 1. Initial chunking
    from data_base.word_chunk_strategy import split_markdown
    initial_chunks = await split_markdown(
        markdown_text,
        pdf_title,
        doc_id,
        chunk_size=parent_chunk_size,
        overlap=200,
    )
    logger.info(f"User {user_id}: Initial split into {len(initial_chunks)} chunks")

    # 2. Create parent-child hierarchy
    from data_base.parent_child_store import (
        create_parent_child_chunks,
    )

    parents, children = create_parent_child_chunks(
        initial_chunks,
        parent_chunk_size=parent_chunk_size,
        child_chunk_size=child_chunk_size,
    )

    # 3. Optional: Proposition indexing on children
    if enable_proposition_indexing:
        try:
            from data_base.proposition_chunker import extract_propositions_from_documents
            children = await extract_propositions_from_documents(
                children,
                max_concurrent=3,
                enabled=True,
            )
            logger.info(f"User {user_id}: Expanded to {len(children)} propositions")
        except ImportError:
            logger.warning("Proposition chunker not available")
        except Exception as e:
            logger.warning(f"Proposition extraction failed (non-fatal): {e}")

    # 4. Index parents/children to persistent stores
    if not children:
        logger.warning("No children to index")
        return 0

    return await _run_user_locked_vector_store_call(
        user_id,
        _persist_hierarchical_index_sync,
        user_id,
        parents,
        children,
    )
