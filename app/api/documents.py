"""API routes for document management: upload, list, task status."""

import os
import uuid
import logging
import redis
from datetime import datetime, timezone

from fastapi import APIRouter, UploadFile, File, HTTPException, Query

from app.config import settings
from app.models.schemas import (
    DocumentUploadResponse,
    DocumentInfo,
    DocumentListResponse,
    TaskStatusResponse,
    TaskStatus,
)
from app.tasks.indexing import index_document

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"])

_redis = redis.Redis.from_url(settings.redis_url, decode_responses=True)


def _get_doc_meta(doc_id: str) -> dict:
    return _redis.hgetall(f"doc:{doc_id}:meta")


@router.post("", response_model=DocumentUploadResponse, status_code=202)
async def upload_document(
    file: UploadFile = File(...),
    title: str = Query(default=None, description="Optional document title"),
):
    """
    Upload a PDF document and start background indexing.
    
    Returns the document ID and Celery task ID for status tracking.
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted")

    doc_id = str(uuid.uuid4())
    doc_title = title or file.filename

    # Save uploaded file
    os.makedirs(settings.upload_dir, exist_ok=True)
    file_path = os.path.join(settings.upload_dir, f"{doc_id}.pdf")
    
    content = await file.read()
    with open(file_path, "wb") as f:
        f.write(content)

    file_size = len(content)
    logger.info(f"Saved upload: doc_id={doc_id}, size={file_size}, path={file_path}")

    # Store initial metadata
    _redis.hset(f"doc:{doc_id}:meta", mapping={
        "title": doc_title,
        "status": "pending",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "file_size": str(file_size),
        "file_path": file_path,
    })
    _redis.sadd("documents:set", doc_id)

    # Launch Celery task
    task = index_document.apply_async(args=[doc_id, file_path, doc_title])
    task_id = task.id

    # Store task_id in metadata
    _redis.hset(f"doc:{doc_id}:meta", "task_id", task_id)

    return DocumentUploadResponse(
        doc_id=doc_id,
        title=doc_title,
        task_id=task_id,
        status=TaskStatus.PENDING,
    )


@router.get("", response_model=DocumentListResponse)
async def list_documents():
    """List all uploaded documents with their status."""
    doc_ids = _redis.smembers("documents:set")
    documents = []

    for doc_id in doc_ids:
        meta = _get_doc_meta(doc_id)
        if not meta:
            continue

        status_str = meta.get("status", "unknown")
        try:
            status = TaskStatus(status_str)
        except ValueError:
            status = TaskStatus.PENDING

        documents.append(DocumentInfo(
            doc_id=doc_id,
            title=meta.get("title", "Unknown"),
            status=status,
            num_chunks=int(meta["num_chunks"]) if "num_chunks" in meta else None,
            created_at=meta.get("created_at"),
            error=meta.get("error"),
        ))

    # Sort by creation time (newest first)
    documents.sort(key=lambda d: d.created_at or "", reverse=True)
    return DocumentListResponse(documents=documents)


@router.get("/tasks/{task_id}", response_model=TaskStatusResponse)
async def get_task_status(task_id: str):
    """Get the status of an indexing task."""
    from app.tasks.celery_app import celery_app

    result = celery_app.AsyncResult(task_id)

    status_map = {
        "PENDING": TaskStatus.PENDING,
        "PROCESSING": TaskStatus.PROCESSING,
        "PROGRESS": TaskStatus.PROCESSING,
        "SUCCESS": TaskStatus.COMPLETED,
        "FAILURE": TaskStatus.FAILED,
        "RETRY": TaskStatus.PROCESSING,
    }

    celery_state = result.state
    status = status_map.get(celery_state, TaskStatus.PENDING)

    response = TaskStatusResponse(
        task_id=task_id,
        status=status,
    )

    if status == TaskStatus.COMPLETED:
        response.result = result.result
        # Try to get doc_id from result
        if isinstance(result.result, dict):
            response.doc_id = result.result.get("doc_id")
    elif status == TaskStatus.FAILED:
        response.error = str(result.result) if result.result else "Unknown error"
        # Try to get doc_id from task metadata
        # Search through document metadata
        for doc_id in _redis.smembers("documents:set"):
            meta = _get_doc_meta(doc_id)
            if meta.get("task_id") == task_id:
                response.doc_id = doc_id
                break
    elif status == TaskStatus.PROCESSING:
        if isinstance(result.info, dict):
            response.doc_id = result.info.get("doc_id")

    return response
