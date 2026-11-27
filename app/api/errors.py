"""Public error contract: domain exceptions, uniform envelope, request IDs.

Every expected and unexpected public failure uses the envelope:

    {"error": {"code", "message", "retryable"}, "request_id": "<uuid4hex>"}

Transient-availability errors (503/504/429) are retryable=True and may carry
a Retry-After hint, surfaced as a response header by the handler.
"""

import logging
import math
import uuid
from collections.abc import Awaitable, Callable
from typing import cast

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

logger = logging.getLogger(__name__)


class AppError(Exception):
    """Base class for expected public failures with a fixed wire contract."""

    status_code: int = 500
    code: str = "INTERNAL_ERROR"
    default_message: str = "Internal server error"
    retryable: bool = False
    # Optional Retry-After hint in seconds; the handler emits the header.
    retry_after: float | None = None

    def __init__(self, message: str | None = None):
        self.message = message or self.default_message
        super().__init__(self.message)


class DocumentNotFoundError(AppError):
    status_code = 404
    code = "DOCUMENT_NOT_FOUND"
    default_message = "Document not found"


class TaskNotFoundError(AppError):
    status_code = 404
    code = "TASK_NOT_FOUND"
    default_message = "Task not found"


class UploadTooLargeError(AppError):
    status_code = 413
    code = "UPLOAD_TOO_LARGE"
    default_message = "Uploaded file exceeds the maximum allowed size"


class DocumentTooLargeError(AppError):
    status_code = 413
    code = "DOCUMENT_TOO_LARGE"
    default_message = "Document exceeds the maximum allowed page count"


class UnsupportedMediaTypeError(AppError):
    status_code = 415
    code = "UNSUPPORTED_MEDIA_TYPE"
    default_message = "Only PDF and DOCX files are accepted"


class EmptyUploadError(AppError):
    status_code = 422
    code = "EMPTY_UPLOAD"
    default_message = "Uploaded file is empty"


class DocumentPageUnreadableError(AppError):
    status_code = 422
    code = "DOCUMENT_PAGE_UNREADABLE"
    default_message = "A document page could not be extracted"


class NoExtractableTextError(AppError):
    status_code = 422
    code = "NO_EXTRACTABLE_TEXT"
    default_message = "Document contains no extractable text"


class DocumentNotReadyError(AppError):
    status_code = 409
    code = "DOCUMENT_NOT_READY"
    default_message = "Document indexing is not complete"


class ReindexRequiredError(AppError):
    status_code = 409
    code = "REINDEX_REQUIRED"
    default_message = (
        "Document was indexed by an incompatible pipeline version; "
        "re-upload it to rebuild the index"
    )


class IndexConfigChangedError(AppError):
    status_code = 409
    code = "INDEX_CONFIG_CHANGED"
    default_message = (
        "Index configuration changed since this document was indexed; "
        "re-upload the document to rebuild the index"
    )


class IdempotencyConflictError(AppError):
    status_code = 409
    code = "IDEMPOTENCY_CONFLICT"
    default_message = "Idempotency key was already used with a different request"


class EvidenceRejectedError(AppError):
    status_code = 502
    code = "EVIDENCE_REJECTED"
    default_message = "Generated answer failed evidence verification"


class LLMOutputInvalidError(AppError):
    status_code = 502
    code = "LLM_OUTPUT_INVALID"
    default_message = "Model produced invalid structured output"


class QuestionTooLongError(AppError):
    status_code = 422
    code = "QUESTION_TOO_LONG"
    default_message = "Question exceeds the available context budget"


class EmbeddingOutputInvalidError(AppError):
    # Deterministic model contract violation — retrying cannot help.
    status_code = 502
    code = "EMBEDDING_OUTPUT_INVALID"
    default_message = "Embedding model returned invalid vectors"


class RerankerOutputInvalidError(AppError):
    # Deterministic model contract violation — retrying cannot help.
    status_code = 502
    code = "RERANKER_OUTPUT_INVALID"
    default_message = "Reranker returned invalid scores"


class DocxConversionFailedError(AppError):
    # Deterministic converter failure (timeout/nonzero exit/missing output).
    status_code = 422
    code = "DOCX_CONVERSION_FAILED"
    default_message = "DOCX conversion failed"


class OcrRequiredError(AppError):
    status_code = 422
    code = "OCR_REQUIRED"
    default_message = "Document has pages without a text layer and OCR is disabled"


class ServiceUnavailableError(AppError):
    # Retry budget exhausted against a transient dependency failure.
    status_code = 503
    code = "SERVICE_UNAVAILABLE"
    default_message = "A required dependency is temporarily unavailable"
    retryable = True


class DeadlineExceededError(AppError):
    # The operation's time budget cannot accommodate another attempt/wait.
    status_code = 504
    code = "DEADLINE_EXCEEDED"
    default_message = "Operation exceeded its time budget"
    retryable = True


class AdmissionRejectedError(AppError):
    # Concurrency limiter queue expired; always carries a Retry-After hint.
    status_code = 429
    code = "ADMISSION_REJECTED"
    default_message = "Server is busy; retry later"
    retryable = True

    def __init__(self, message: str | None = None, *, retry_after: float = 1.0):
        super().__init__(message)
        self.retry_after = retry_after


def build_envelope(code: str, message: str, retryable: bool, request_id: str) -> dict:
    return {
        "error": {"code": code, "message": message, "retryable": retryable},
        "request_id": request_id,
    }


def _request_id(request: Request) -> str:
    rid = getattr(request.state, "request_id", None)
    return rid if isinstance(rid, str) and rid else uuid.uuid4().hex


class RequestIdMiddleware(BaseHTTPMiddleware):
    """Assign a server-generated request ID to every request.

    Note: on unhandled exceptions the 500 response is produced by Starlette's
    outer ServerErrorMiddleware, so the X-Request-ID header is absent there;
    the envelope still carries the request ID from request.state.
    """

    async def dispatch(self, request, call_next):
        request.state.request_id = uuid.uuid4().hex
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response


async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
    headers = None
    if exc.retry_after is not None:
        # Ceil so a fractional hint never tells the client to retry early.
        headers = {"Retry-After": str(max(1, math.ceil(exc.retry_after)))}
    return JSONResponse(
        status_code=exc.status_code,
        content=build_envelope(exc.code, exc.message, exc.retryable, _request_id(request)),
        headers=headers,
    )


async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    # Never leak exc.errors() internals; the message stays generic.
    return JSONResponse(
        status_code=422,
        content=build_envelope(
            "VALIDATION_ERROR", "Request validation failed", False, _request_id(request)
        ),
    )


async def http_exception_handler(
    request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    code = "NOT_FOUND" if exc.status_code == 404 else "HTTP_ERROR"
    message = exc.detail if isinstance(exc.detail, str) else "HTTP error"
    return JSONResponse(
        status_code=exc.status_code,
        content=build_envelope(code, message, False, _request_id(request)),
    )


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    request_id = _request_id(request)
    logger.error("Unhandled error request_id=%s: %s", request_id, exc, exc_info=exc)
    return JSONResponse(
        status_code=500,
        content=build_envelope(
            "INTERNAL_ERROR", "Internal server error", False, request_id
        ),
    )


# Starlette types handlers as taking a bare Exception; our handlers narrow
# the exception parameter, which is safe by registration (each handler is
# bound to its exception class).
_Handler = Callable[[Request, Exception], "Response | Awaitable[Response]"]


def register_error_handlers(app: FastAPI) -> None:
    """Install the request-ID middleware and uniform error handlers."""
    app.add_middleware(RequestIdMiddleware)
    app.add_exception_handler(AppError, cast(_Handler, app_error_handler))
    app.add_exception_handler(
        RequestValidationError, cast(_Handler, validation_exception_handler)
    )
    app.add_exception_handler(
        StarletteHTTPException, cast(_Handler, http_exception_handler)
    )
    app.add_exception_handler(Exception, cast(_Handler, unhandled_exception_handler))
