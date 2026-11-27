"""API route for question answering over documents."""

import logging

from fastapi import APIRouter, Depends

from app.models.schemas import QuestionRequest, AnswerResponse
from app.services.fingerprint import get_current_index_fingerprint
from app.services.job_store import JobStore, get_job_store
from app.services.reliability import get_qa_admission
from app.services.search import answer_question

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/questions", tags=["questions"])


@router.post("/{doc_id}/ask", response_model=AnswerResponse)
def ask_question(
    doc_id: str,
    request: QuestionRequest,
    job_store: JobStore = Depends(get_job_store),
):
    """
    Ask a question about a specific document.

    The answer is generated strictly from the document's accepted, published
    indexing run. Synchronous handler: FastAPI runs it in the threadpool, so
    the blocking search stack below never stalls the event loop — and the
    admission permit is acquired and released in the same worker thread, so
    a cancelled client cannot free the limiter while work continues.

    Concurrency is bounded by the QA admission controller: excess requests
    wait up to QA_QUEUE_TIMEOUT_SECONDS, then fail 429 ADMISSION_REJECTED
    with a Retry-After hint.

    Raises 404 for unknown documents, 409 DOCUMENT_NOT_READY while indexing
    is incomplete or failed, 409 REINDEX_REQUIRED for legacy documents, and
    409 INDEX_CONFIG_CHANGED when the stored index fingerprint is stale.

    Set debug=true to include diagnostic information about the search pipeline.
    """
    run_id = job_store.resolve_queryable_run(
        doc_id, current_fingerprint=get_current_index_fingerprint()
    )
    with get_qa_admission().slot():
        return answer_question(
            doc_id=doc_id,
            run_id=run_id,
            question=request.question,
            include_debug=request.debug,
        )
