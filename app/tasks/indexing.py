"""Celery tasks for document indexing."""

import json
import logging
import redis

from app.tasks.celery_app import celery_app
from app.config import settings
from app.services.pdf_parser import pdf_to_markdown
from app.services.chunker import chunk_markdown
from app.services.bm25_encoder import BM25Encoder
from app.services.vector_store import vector_store
from app.services.search import embedding_service, set_global_bm25

logger = logging.getLogger(__name__)

# Redis client for document metadata
_redis = redis.Redis.from_url(settings.redis_url, decode_responses=True)


def _set_doc_meta(doc_id: str, **kwargs) -> None:
    """Store/update document metadata in Redis."""
    key = f"doc:{doc_id}:meta"
    _redis.hset(key, mapping={k: str(v) for k, v in kwargs.items()})


def _get_doc_meta(doc_id: str) -> dict:
    """Retrieve document metadata from Redis."""
    key = f"doc:{doc_id}:meta"
    return _redis.hgetall(key)


def _register_doc(doc_id: str) -> None:
    """Add doc_id to the global set of known documents."""
    _redis.sadd("documents:set", doc_id)


@celery_app.task(
    bind=True,
    name="app.tasks.indexing.index_document",
    max_retries=2,
    default_retry_delay=30,
)
def index_document(self, doc_id: str, file_path: str, title: str) -> dict:
    """
    Background task: parse PDF, chunk, embed, and index into Qdrant.
    
    Steps:
    1. Parse PDF → Markdown with page markers
    2. Chunk Markdown → fragments with metadata
    3. Build BM25 index on all chunks
    4. Compute dense embeddings for all chunks
    5. Compute sparse (BM25) vectors for all chunks
    6. Upsert into Qdrant
    7. Update global BM25 index for query-time sparse encoding
    """
    try:
        # Update status
        _set_doc_meta(doc_id, status="processing", title=title)
        _register_doc(doc_id)
        self.update_state(state="PROCESSING", meta={"doc_id": doc_id})

        # 1. Parse PDF
        logger.info(f"[{doc_id}] Step 1: Parsing PDF")
        markdown = pdf_to_markdown(file_path)

        # 2. Chunk
        logger.info(f"[{doc_id}] Step 2: Chunking markdown")
        chunks = chunk_markdown(markdown, doc_id=doc_id, doc_title=title)
        if not chunks:
            raise ValueError("No chunks produced from document")

        # 3. Build BM25 index
        logger.info(f"[{doc_id}] Step 3: Building BM25 index")
        bm25 = BM25Encoder(k1=settings.bm25_k1, b=settings.bm25_b)
        bm25.fit([c["text"] for c in chunks])

        # 4. Dense embeddings
        logger.info(f"[{doc_id}] Step 4: Computing dense embeddings for {len(chunks)} chunks")
        dense_vectors = embedding_service.embed_texts([c["text"] for c in chunks])

        # 5. Sparse vectors
        logger.info(f"[{doc_id}] Step 5: Computing sparse BM25 vectors")
        sparse_vectors = bm25.encode_batch([c["text"] for c in chunks])

        # 6. Upsert to Qdrant
        logger.info(f"[{doc_id}] Step 6: Upserting to Qdrant")
        vector_store.ensure_collection()
        vector_store.upsert_chunks(chunks, dense_vectors, sparse_vectors)

        # 7. Update global BM25 (merge with existing if needed)
        # For simplicity, rebuild global BM25 from all chunks in the collection
        # In production, you'd want an incremental update
        logger.info(f"[{doc_id}] Step 7: Updating global BM25 index")
        _rebuild_global_bm25()

        # Update metadata
        _set_doc_meta(
            doc_id,
            status="completed",
            num_chunks=str(len(chunks)),
        )

        logger.info(f"[{doc_id}] Indexing completed: {len(chunks)} chunks")
        return {
            "doc_id": doc_id,
            "num_chunks": len(chunks),
            "status": "completed",
        }

    except Exception as exc:
        logger.error(f"[{doc_id}] Indexing failed: {exc}", exc_info=True)
        _set_doc_meta(doc_id, status="failed", error=str(exc))
        raise


def _rebuild_global_bm25() -> None:
    """
    Rebuild the global BM25 encoder from all chunks in Qdrant.
    Called after each indexing job to keep the query-time BM25 up to date.
    """
    all_texts = []
    offset = None
    while True:
        result = vector_store.client.scroll(
            collection_name=settings.qdrant_collection,
            limit=200,
            offset=offset,
            with_payload=["text"],
            with_vectors=False,
        )
        points, next_offset = result
        if not points:
            break
        for p in points:
            if p.payload and "text" in p.payload:
                all_texts.append(p.payload["text"])
        if next_offset is None:
            break
        offset = next_offset

    if all_texts:
        bm25 = BM25Encoder(k1=settings.bm25_k1, b=settings.bm25_b)
        bm25.fit(all_texts)
        set_global_bm25(bm25)
        logger.info(f"Global BM25 rebuilt with {len(all_texts)} chunks")
    else:
        logger.warning("No chunks found for global BM25 rebuild")
