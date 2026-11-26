"""API route for question answering over documents."""

import logging
import redis

from fastapi import APIRouter, HTTPException

from app.config import settings
from app.models.schemas import QuestionRequest, AnswerResponse
from app.services.search import answer_question

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/questions", tags=["questions"])

_redis = redis.Redis.from_url(settings.redis_url, decode_responses=True)


@router.post("/{doc_id}/ask", response_model=AnswerResponse)
async def ask_question(doc_id: str, request: QuestionRequest):
    """
    Ask a question about a specific document.
    
    The answer is generated strictly from the document content.
    If the answer is not found in the document, found=false is returned.
    
    Set debug=true to include diagnostic information about the search pipeline.
    """
    # Verify document exists and is indexed
    meta = _redis.hgetall(f"doc:{doc_id}:meta")
    if not meta:
        raise HTTPException(status_code=404, detail=f"Document {doc_id} not found")

    status = meta.get("status", "")
    if status != "completed":
        raise HTTPException(
            status_code=409,
            detail=f"Document indexing is not complete (current status: {status}). "
                   f"Please wait for indexing to finish.",
        )

    try:
        response = await answer_question(
            doc_id=doc_id,
            question=request.question,
            include_debug=request.debug,
        )
        return response
    except Exception as e:
        logger.error(f"Error answering question for doc {doc_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error processing question: {str(e)}")
