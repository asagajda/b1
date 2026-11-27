"""FastAPI application entry point."""

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import settings
from app.api.documents import router as documents_router
from app.api.errors import register_error_handlers
from app.api.health import router as health_router
from app.api.questions import router as questions_router
from app.services.vector_store import vector_store
from app.services.reranker import reranker
from app.services.search import embedding_service
from app.services.sparse_encoder import sparse_encoder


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

    # Ensure the Qdrant collection exists and is compatible. Transient
    # failures retry inside ensure_collection with a bounded budget; if that
    # budget is exhausted the exception propagates and startup FAILS — the
    # service must not come up unable to serve its core dependency.
    vector_store.ensure_collection()
    logger.info("Qdrant collection ready")

    # Pre-load embedding model (so first query is fast)
    try:
        _ = embedding_service.model
        logger.info("Embedding model pre-loaded")
    except Exception as e:
        logger.warning(f"Could not pre-load embedding model: {e}")

    # Pre-load sparse encoder (downloads tokenizer/stopword files on first run)
    try:
        _ = sparse_encoder.model
        logger.info("Sparse encoder pre-loaded")
    except Exception as e:
        logger.warning(f"Could not pre-load sparse encoder: {e}")

    # Pre-load reranker; readiness reports not-ready until every model is usable
    try:
        _ = reranker.model
        logger.info("Reranker pre-loaded")
    except Exception as e:
        logger.warning(f"Could not pre-load reranker: {e}")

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

register_error_handlers(app)

app.include_router(health_router)
app.include_router(documents_router)
app.include_router(questions_router)
