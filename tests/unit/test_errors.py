"""Public error-envelope contract tests on a minimal app.

The real routers pull the full runtime stack (celery/qdrant/torch), so these
tests register the same handlers via register_error_handlers on a minimal
FastAPI app — the exact function app.main calls.
"""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.errors import (
    AdmissionRejectedError,
    DeadlineExceededError,
    DocxConversionFailedError,
    DocumentNotFoundError,
    DocumentNotReadyError,
    DocumentPageUnreadableError,
    DocumentTooLargeError,
    EmptyUploadError,
    EmbeddingOutputInvalidError,
    EvidenceRejectedError,
    IdempotencyConflictError,
    IndexConfigChangedError,
    LLMOutputInvalidError,
    NoExtractableTextError,
    OcrRequiredError,
    QuestionTooLongError,
    ReindexRequiredError,
    RerankerOutputInvalidError,
    ServiceUnavailableError,
    TaskNotFoundError,
    UnsupportedMediaTypeError,
    UploadTooLargeError,
    register_error_handlers,
)

CANARY = "canary-secret-detail"


def make_client() -> TestClient:
    app = FastAPI()
    register_error_handlers(app)

    @app.get("/documents/{doc_id}")
    def get_document(doc_id: str):
        raise DocumentNotFoundError(f"Document {doc_id} not found")

    @app.get("/raise/{kind}")
    def raise_kind(kind: str):
        errors = {
            "upload_too_large": UploadTooLargeError,
            "document_too_large": DocumentTooLargeError,
            "unsupported_media": UnsupportedMediaTypeError,
            "empty_upload": EmptyUploadError,
            "page_unreadable": DocumentPageUnreadableError,
            "no_text": NoExtractableTextError,
            "task_not_found": TaskNotFoundError,
            "not_ready": DocumentNotReadyError,
            "reindex_required": ReindexRequiredError,
            "index_config_changed": IndexConfigChangedError,
            "idempotency_conflict": IdempotencyConflictError,
            "evidence_rejected": EvidenceRejectedError,
            "llm_output_invalid": LLMOutputInvalidError,
            "question_too_long": QuestionTooLongError,
            "embedding_output_invalid": EmbeddingOutputInvalidError,
            "reranker_output_invalid": RerankerOutputInvalidError,
            "docx_conversion_failed": DocxConversionFailedError,
            "ocr_required": OcrRequiredError,
            "service_unavailable": ServiceUnavailableError,
            "deadline_exceeded": DeadlineExceededError,
        }
        raise errors[kind]()

    @app.get("/busy")
    def busy():
        raise AdmissionRejectedError(retry_after=7.5)

    @app.get("/busy-no-hint")
    def busy_no_hint():
        raise AdmissionRejectedError()

    @app.get("/needs-param")
    def needs_param(q: int):
        return {"q": q}

    @app.get("/boom")
    def boom():
        raise RuntimeError(CANARY)

    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture(scope="module")
def client() -> TestClient:
    return make_client()


def assert_envelope(body: dict, code: str, retryable: bool = False):
    assert set(body.keys()) == {"error", "request_id"}
    assert set(body["error"].keys()) == {"code", "message", "retryable"}
    assert body["error"]["code"] == code
    assert body["error"]["retryable"] is retryable
    assert isinstance(body["error"]["message"], str) and body["error"]["message"]
    assert isinstance(body["request_id"], str) and body["request_id"]


def test_unknown_document_returns_404_envelope(client):
    response = client.get("/documents/nope")
    assert response.status_code == 404
    assert_envelope(response.json(), "DOCUMENT_NOT_FOUND")
    assert response.headers["X-Request-ID"] == response.json()["request_id"]


@pytest.mark.parametrize(
    "kind,status,code",
    [
        ("upload_too_large", 413, "UPLOAD_TOO_LARGE"),
        ("document_too_large", 413, "DOCUMENT_TOO_LARGE"),
        ("unsupported_media", 415, "UNSUPPORTED_MEDIA_TYPE"),
        ("empty_upload", 422, "EMPTY_UPLOAD"),
        ("page_unreadable", 422, "DOCUMENT_PAGE_UNREADABLE"),
        ("no_text", 422, "NO_EXTRACTABLE_TEXT"),
        ("task_not_found", 404, "TASK_NOT_FOUND"),
        ("not_ready", 409, "DOCUMENT_NOT_READY"),
        ("reindex_required", 409, "REINDEX_REQUIRED"),
        ("index_config_changed", 409, "INDEX_CONFIG_CHANGED"),
        ("idempotency_conflict", 409, "IDEMPOTENCY_CONFLICT"),
        ("evidence_rejected", 502, "EVIDENCE_REJECTED"),
        ("llm_output_invalid", 502, "LLM_OUTPUT_INVALID"),
        ("question_too_long", 422, "QUESTION_TOO_LONG"),
        ("embedding_output_invalid", 502, "EMBEDDING_OUTPUT_INVALID"),
        ("reranker_output_invalid", 502, "RERANKER_OUTPUT_INVALID"),
        ("docx_conversion_failed", 422, "DOCX_CONVERSION_FAILED"),
        ("ocr_required", 422, "OCR_REQUIRED"),
    ],
)
def test_domain_error_status_mapping(client, kind, status, code):
    response = client.get(f"/raise/{kind}")
    assert response.status_code == status
    assert_envelope(response.json(), code)


def test_request_validation_error_uses_envelope(client):
    response = client.get("/needs-param")
    assert response.status_code == 422
    body = response.json()
    assert_envelope(body, "VALIDATION_ERROR")
    assert "detail" not in body  # FastAPI default shape is replaced


@pytest.mark.parametrize(
    "kind,status,code",
    [
        ("service_unavailable", 503, "SERVICE_UNAVAILABLE"),
        ("deadline_exceeded", 504, "DEADLINE_EXCEEDED"),
    ],
)
def test_transient_error_status_mapping_is_retryable(client, kind, status, code):
    response = client.get(f"/raise/{kind}")
    assert response.status_code == status
    assert_envelope(response.json(), code, retryable=True)
    # No Retry-After hint is invented when the error carries none.
    assert "retry-after" not in response.headers


def test_admission_rejected_is_429_with_retry_after_header(client):
    response = client.get("/busy")
    assert response.status_code == 429
    assert_envelope(response.json(), "ADMISSION_REJECTED", retryable=True)
    # Fractional seconds round up so the client never retries early.
    assert response.headers["Retry-After"] == "8"


def test_admission_rejected_without_hint_has_default_retry_after(client):
    response = client.get("/busy-no-hint")
    assert response.status_code == 429
    assert response.headers["Retry-After"] == "1"


def test_unexpected_exception_is_generic_500(client):
    response = client.get("/boom")
    assert response.status_code == 500
    assert_envelope(response.json(), "INTERNAL_ERROR")
    assert response.json()["error"]["message"] == "Internal server error"
    assert CANARY not in response.text


def test_unknown_path_returns_404_envelope(client):
    response = client.get("/does-not-exist")
    assert response.status_code == 404
    assert_envelope(response.json(), "NOT_FOUND")


def test_request_ids_differ_per_request(client):
    first = client.get("/documents/a").json()["request_id"]
    second = client.get("/documents/b").json()["request_id"]
    assert first != second
