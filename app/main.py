"""FastAPI application entry point."""

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import settings
from app.api.documents import router as documents_router
from app.api.questions import router as questions_router
from app.services.vector_store import vector_store
from app.services.search import embedding_service, get_global_bm25
from app.tasks.indexing import _rebuild_global_bm25


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup/shutdown lifecycle."""
    # Startup
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger = logging.getLogger(__name__)
    logger.info("Starting Document Q&A service")

    # Ensure upload directory exists
    os.makedirs(settings.upload_dir, exist_ok=True)

    # Ensure Qdrant collection exists
    try:
        vector_store.ensure_collection()
        logger.info("Qdrant collection ready")
    except Exception as e:
        logger.warning(f"Qdrant not available at startup (will retry): {e}")

    # Pre-load embedding model (so first query is fast)
    try:
        _ = embedding_service.model
        logger.info("Embedding model pre-loaded")
    except Exception as e:
        logger.warning(f"Could not pre-load embedding model: {e}")

    # Rebuild global BM25 from existing data
    try:
        _rebuild_global_bm25()
        bm25 = get_global_bm25()
        if bm25:
            logger.info(f"Global BM25 loaded: {bm25.n_docs} docs, vocab={len(bm25.vocab)}")
        else:
            logger.info("No existing data for BM25 (will build on first indexing)")
    except Exception as e:
        logger.warning(f"Could not rebuild global BM25: {e}")

    yield

    # Shutdown
    logger.info("Shutting down Document Q&A service")


app = FastAPI(
    title="Document Q&A Service",
    description=(
        "Backend service for document ingestion, indexing, and question answering. "
        "Upload PDF documents, wait for indexing, then ask questions. "
        "Answers are generated strictly from document content with citations."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(documents_router)
app.include_router(questions_router)


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "ok"}
