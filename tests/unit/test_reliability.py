"""Retry/deadline wrapper, real-exception classification, admission control.

Classification tests use the REAL installed exception classes (httpx, redis,
qdrant-client, openai, ollama) — no lookalike fakes — so the retry contract is
pinned against actual dependency behavior. Wrapper mechanics use an injected
fake clock so attempt counts, sleeps, and deadline math are exact.
"""

import threading
import time

import httpx
import openai
import ollama
import pytest
import redis.exceptions
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app.api.errors import (
    AdmissionRejectedError,
    DeadlineExceededError,
    DocumentNotFoundError,
    LLMOutputInvalidError,
    ServiceUnavailableError,
)
from app.services.reliability import (
    AdmissionController,
    Deadline,
    RetryPolicy,
    call_with_retry,
    is_retryable,
    retry_after_seconds,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _request() -> httpx.Request:
    return httpx.Request("POST", "http://dependency.invalid/v1/op")


def _unexpected_response(status: int, headers: dict | None = None) -> UnexpectedResponse:
    return UnexpectedResponse(
        status_code=status,
        reason_phrase="reason",
        content=b"body",
        headers=httpx.Headers(headers or {}),
    )


def _openai_status_error(cls, status: int, headers: dict | None = None):
    response = httpx.Response(status, request=_request(), headers=headers or {})
    return cls("provider message with canary-secret-detail", response=response, body=None)


class FakeClock:
    """Deterministic monotonic clock: sleep() advances time and is recorded."""

    def __init__(self):
        self.t = 1000.0
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        assert seconds >= 0, "never sleep a negative delay"
        self.sleeps.append(seconds)
        self.t += seconds


POLICY = RetryPolicy(max_attempts=3, base_delay_seconds=0.5, max_delay_seconds=4.0)


def run(fn, *, policy=POLICY, deadline_seconds=60.0, clock=None, uniform=None):
    clock = clock or FakeClock()
    return (
        call_with_retry(
            fn,
            policy=policy,
            deadline=Deadline(deadline_seconds, now=clock.now),
            sleep=clock.sleep,
            now=clock.now,
            uniform=uniform or (lambda lo, hi: hi),  # worst-case jitter
        ),
        clock,
    )


# ---------------------------------------------------------------------------
# Classification: real exception classes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "exc",
    [
        httpx.ConnectTimeout("connect timed out"),
        httpx.ReadTimeout("read timed out"),
        httpx.ConnectError("connection refused"),
        httpx.ReadError("connection reset"),
        httpx.PoolTimeout("pool exhausted"),
    ],
)
def test_httpx_transport_failures_are_retryable(exc):
    assert is_retryable(exc) is True


def test_httpx_status_error_retries_only_selected_statuses():
    response = httpx.Response(503, request=_request())
    exc = httpx.HTTPStatusError("boom", request=_request(), response=response)
    assert is_retryable(exc) is True
    response = httpx.Response(404, request=_request())
    exc = httpx.HTTPStatusError("boom", request=_request(), response=response)
    assert is_retryable(exc) is False


def test_qdrant_response_handling_exception_follows_wrapped_source():
    wrapped_timeout = ResponseHandlingException(source=httpx.ConnectTimeout("t"))
    assert is_retryable(wrapped_timeout) is True
    wrapped_read = ResponseHandlingException(source=httpx.ReadError("r"))
    assert is_retryable(wrapped_read) is True
    wrapped_bug = ResponseHandlingException(source=ValueError("not transport"))
    assert is_retryable(wrapped_bug) is False


@pytest.mark.parametrize("status", [408, 429, 500, 502, 503, 504])
def test_qdrant_unexpected_response_retries_selected_statuses(status):
    assert is_retryable(_unexpected_response(status)) is True


@pytest.mark.parametrize("status", [400, 401, 403, 404, 409, 422])
def test_qdrant_unexpected_response_never_retries_client_errors(status):
    assert is_retryable(_unexpected_response(status)) is False


def test_redis_connection_and_timeout_are_retryable():
    assert is_retryable(redis.exceptions.ConnectionError("down")) is True
    assert is_retryable(redis.exceptions.TimeoutError("slow")) is True
    # A server-side command error is deterministic — never retried.
    assert is_retryable(redis.exceptions.ResponseError("WRONGTYPE")) is False


def test_openai_transport_failures_are_retryable():
    assert is_retryable(openai.APITimeoutError(request=_request())) is True
    assert is_retryable(
        openai.APIConnectionError(message="conn", request=_request())
    ) is True


def test_openai_status_errors_retry_selected_statuses_only():
    assert is_retryable(_openai_status_error(openai.RateLimitError, 429)) is True
    assert is_retryable(_openai_status_error(openai.InternalServerError, 500)) is True
    assert is_retryable(_openai_status_error(openai.AuthenticationError, 401)) is False
    assert is_retryable(
        _openai_status_error(openai.PermissionDeniedError, 403)
    ) is False
    assert is_retryable(
        _openai_status_error(openai.UnprocessableEntityError, 422)
    ) is False


def test_ollama_transport_retries_and_status_is_selective():
    assert is_retryable(ollama.RequestError("connection refused")) is True
    assert is_retryable(ollama.ResponseError("boom", status_code=500)) is True
    assert is_retryable(ollama.ResponseError("boom", status_code=503)) is True
    assert is_retryable(ollama.ResponseError("missing", status_code=404)) is False
    assert is_retryable(ollama.ResponseError("unknown")) is False  # status -1


def test_app_errors_and_deterministic_failures_never_retry():
    assert is_retryable(DocumentNotFoundError()) is False
    assert is_retryable(LLMOutputInvalidError()) is False
    assert is_retryable(ServiceUnavailableError()) is False  # already mapped
    assert is_retryable(ValueError("schema")) is False
    assert is_retryable(RuntimeError("evidence")) is False
    assert is_retryable(KeyboardInterrupt()) is False


# ---------------------------------------------------------------------------
# Retry-After parsing
# ---------------------------------------------------------------------------


def test_retry_after_parsed_from_qdrant_and_openai_headers():
    exc = _unexpected_response(429, headers={"Retry-After": "3"})
    assert retry_after_seconds(exc) == 3.0
    exc = _openai_status_error(openai.RateLimitError, 429, headers={"Retry-After": "1.5"})
    assert retry_after_seconds(exc) == 1.5


def test_retry_after_absent_or_invalid_is_none():
    assert retry_after_seconds(_unexpected_response(429)) is None
    assert retry_after_seconds(_unexpected_response(429, {"Retry-After": "soon"})) is None
    assert retry_after_seconds(_unexpected_response(429, {"Retry-After": "-2"})) is None
    assert retry_after_seconds(httpx.ConnectTimeout("t")) is None
    assert retry_after_seconds(ValueError("x")) is None


def test_retry_after_zero_is_valid_and_immediate():
    exc = _unexpected_response(503, headers={"Retry-After": "0"})
    assert retry_after_seconds(exc) == 0.0


# ---------------------------------------------------------------------------
# Deadline
# ---------------------------------------------------------------------------


def test_deadline_remaining_decreases_with_clock():
    clock = FakeClock()
    deadline = Deadline(10.0, now=clock.now)
    assert deadline.remaining() == 10.0
    clock.t += 4.0
    assert deadline.remaining() == 6.0
    clock.t += 7.0
    assert deadline.remaining() < 0


# ---------------------------------------------------------------------------
# Wrapper mechanics
# ---------------------------------------------------------------------------


def test_success_on_first_attempt_makes_one_call_and_no_sleep():
    calls = []

    def fn():
        calls.append(1)
        return "ok"

    result, clock = run(fn)
    assert result == "ok"
    assert len(calls) == 1
    assert clock.sleeps == []


def test_transient_failure_then_success_retries_once():
    attempts = []

    def fn():
        attempts.append(1)
        if len(attempts) == 1:
            raise httpx.ConnectTimeout("t")
        return "ok"

    result, clock = run(fn)
    assert result == "ok"
    assert len(attempts) == 2
    assert clock.sleeps == [0.5]  # base * 2**0 with worst-case jitter


def test_persistent_retryable_failure_exhausts_exact_attempts_then_503():
    attempts = []

    def fn():
        attempts.append(1)
        raise httpx.ConnectTimeout("t")

    with pytest.raises(ServiceUnavailableError) as excinfo:
        run(fn)
    assert len(attempts) == 3  # exactly max_attempts, no more
    assert isinstance(excinfo.value.__cause__, httpx.ConnectTimeout)


def test_backoff_is_bounded_exponential_with_full_jitter():
    def fn():
        raise httpx.ConnectTimeout("t")

    clock = FakeClock()
    with pytest.raises(ServiceUnavailableError):
        run(fn, clock=clock)  # uniform -> hi
    assert clock.sleeps == [0.5, 1.0]

    clock = FakeClock()
    with pytest.raises(ServiceUnavailableError):
        run(fn, clock=clock, uniform=lambda lo, hi: lo)  # full jitter can be ~0
    assert clock.sleeps == [0.0, 0.0]

    # Delay ceiling caps the exponential growth.
    clock = FakeClock()
    with pytest.raises(ServiceUnavailableError):
        run(
            fn,
            policy=RetryPolicy(3, base_delay_seconds=10.0, max_delay_seconds=4.0),
            clock=clock,
        )
    assert clock.sleeps == [4.0, 4.0]


def test_non_retryable_failure_propagates_unchanged_after_one_call():
    attempts = []

    def fn():
        attempts.append(1)
        raise ValueError("schema violation")

    with pytest.raises(ValueError, match="schema violation"):
        run(fn)
    assert len(attempts) == 1


def test_app_error_is_never_retried():
    attempts = []

    def fn():
        attempts.append(1)
        raise LLMOutputInvalidError()

    with pytest.raises(LLMOutputInvalidError):
        run(fn)
    assert len(attempts) == 1


def test_retry_after_header_replaces_backoff_when_it_fits():
    attempts = []

    def fn():
        attempts.append(1)
        if len(attempts) == 1:
            raise _unexpected_response(429, headers={"Retry-After": "2"})
        return "ok"

    result, clock = run(fn)
    assert result == "ok"
    assert clock.sleeps == [2.0]


def test_retry_after_beyond_remaining_deadline_fails_504_without_sleeping():
    def fn():
        raise _unexpected_response(429, headers={"Retry-After": "5"})

    with pytest.raises(DeadlineExceededError):
        run(fn, deadline_seconds=1.0)


def test_backoff_beyond_remaining_deadline_fails_504_without_sleeping():
    def fn():
        raise httpx.ConnectTimeout("t")

    clock = FakeClock()
    with pytest.raises(DeadlineExceededError):
        run(
            fn,
            policy=RetryPolicy(3, base_delay_seconds=10.0, max_delay_seconds=10.0),
            deadline_seconds=5.0,
            clock=clock,
        )
    assert clock.sleeps == []  # never sleep beyond the remaining deadline


def test_total_sleep_never_exceeds_deadline():
    def fn():
        raise httpx.ConnectTimeout("t")

    clock = FakeClock()
    with pytest.raises((ServiceUnavailableError, DeadlineExceededError)):
        run(fn, deadline_seconds=1.2, clock=clock)
    assert sum(clock.sleeps) <= 1.2


def test_single_attempt_policy_maps_retryable_failure_to_503():
    attempts = []

    def fn():
        attempts.append(1)
        raise httpx.ConnectTimeout("t")

    with pytest.raises(ServiceUnavailableError):
        run(fn, policy=RetryPolicy(1, 0.5, 4.0))
    assert len(attempts) == 1


def test_retry_policy_from_settings_matches_configuration():
    from app.config import settings

    policy = RetryPolicy.from_settings()
    assert policy.max_attempts == settings.retry_max_attempts
    assert policy.base_delay_seconds == settings.retry_base_delay_seconds
    assert policy.max_delay_seconds == settings.retry_max_delay_seconds


def test_wrapper_logs_metadata_only_not_exception_messages(caplog):
    canary = "canary-secret-detail"

    def fn():
        raise _openai_status_error(openai.RateLimitError, 429)

    with caplog.at_level("INFO"):
        with pytest.raises(ServiceUnavailableError):
            run(fn)
    log_text = "\n".join(record.getMessage() for record in caplog.records)
    assert "RateLimitError" in log_text  # type name is fine
    assert canary not in log_text  # message content never logged


# ---------------------------------------------------------------------------
# The deadline bounds attempt execution, not only sleeps
# ---------------------------------------------------------------------------


def test_no_new_attempt_starts_once_the_deadline_has_expired():
    clock = FakeClock()
    calls = []

    def fn():
        calls.append(1)
        if len(calls) == 1:
            # Exact binary fractions: the attempt consumes 9.5s of the 10s
            # budget and the server's Retry-After consumes the rest exactly.
            clock.t += 9.5
            raise _unexpected_response(503, headers={"Retry-After": "0.5"})
        return "ok"

    with pytest.raises(DeadlineExceededError):
        call_with_retry(
            fn,
            policy=POLICY,
            deadline=Deadline(10.0, now=clock.now),
            sleep=clock.sleep,
            now=clock.now,
        )
    assert len(calls) == 1, "no attempt may start after the deadline expired"


def test_expired_deadline_fails_504_before_the_first_attempt():
    clock = FakeClock()
    deadline = Deadline(5.0, now=clock.now)
    clock.t += 5.0  # the budget expires before any attempt
    calls = []

    def fn():
        calls.append(1)
        return "ok"

    with pytest.raises(DeadlineExceededError):
        call_with_retry(
            fn,
            policy=POLICY,
            deadline=deadline,
            sleep=clock.sleep,
            now=clock.now,
        )
    assert calls == []


def test_attempts_exhausted_with_time_remaining_maps_to_503_not_504():
    def fn():
        raise httpx.ConnectTimeout("t")

    with pytest.raises(ServiceUnavailableError):
        run(fn, deadline_seconds=60.0)


def test_retry_after_cannot_consume_budget_then_launch_a_full_duration_attempt():
    clock = FakeClock()
    seen_remaining = []

    def fn(remaining: float):
        seen_remaining.append(remaining)
        if len(seen_remaining) == 1:
            clock.t += 0.1
            raise _unexpected_response(503, headers={"Retry-After": "9.8"})
        return "ok"

    result = call_with_retry(
        fn,
        policy=POLICY,
        deadline=Deadline(10.0, now=clock.now),
        sleep=clock.sleep,
        now=clock.now,
        pass_remaining=True,
    )
    assert result == "ok"
    assert seen_remaining[0] == 10.0
    # The 9.8s server hint was honored, so the next attempt may only use the
    # ~0.1s that is left — never the full configured attempt timeout.
    assert seen_remaining[1] == pytest.approx(0.1, abs=1e-9)


# ---------------------------------------------------------------------------
# VectorStore uses the shared wrapper (regression: tenacity caught only
# builtin ConnectionError/TimeoutError, never qdrant's ResponseHandlingException)
# ---------------------------------------------------------------------------


def _valid_query_inputs():
    from qdrant_client.models import SparseVector

    from app.config import settings

    dense = [0.01] * settings.embedding_dim
    sparse = SparseVector(indices=[1, 2], values=[0.5, 0.25])
    return dense, sparse


class _FlakyQdrantClient:
    def __init__(self, failures: int):
        self.failures = failures
        self.calls = 0

    def query_points(self, **kwargs):
        self.calls += 1
        if self.calls <= self.failures:
            raise ResponseHandlingException(source=httpx.ConnectTimeout("t"))

        class _Result:
            points: list = []

        return _Result()


def test_hybrid_search_retries_qdrant_transport_failures_via_shared_wrapper():
    from app.services.vector_store import VectorStore

    store = VectorStore.__new__(VectorStore)  # no real client construction
    store.collection = "test"
    store.client = _FlakyQdrantClient(failures=2)
    dense, sparse = _valid_query_inputs()

    result = store.hybrid_search("d1", "r1", dense, sparse)

    assert result == []
    assert store.client.calls == 3  # two transport failures, then success


def test_hybrid_search_validation_errors_are_not_retried():
    from app.api.errors import EmbeddingOutputInvalidError
    from app.services.vector_store import VectorStore

    store = VectorStore.__new__(VectorStore)
    store.collection = "test"
    store.client = _FlakyQdrantClient(failures=0)
    _, sparse = _valid_query_inputs()

    with pytest.raises(EmbeddingOutputInvalidError):
        store.hybrid_search("d1", "r1", [0.1, 0.2], sparse)  # wrong dimension
    assert store.client.calls == 0  # failed before any Qdrant call


# ---------------------------------------------------------------------------
# Admission control
# ---------------------------------------------------------------------------


def test_slot_acquires_and_releases():
    controller = AdmissionController(max_concurrent=1, queue_timeout_seconds=1.0)
    with controller.slot():
        pass
    # Fully released: two immediate non-blocking acquires would both succeed
    # only if the permit came back; probe via a second slot.
    with controller.slot():
        pass


def test_second_request_waits_within_bound_then_proceeds():
    controller = AdmissionController(max_concurrent=1, queue_timeout_seconds=5.0)
    acquired = threading.Event()
    outcome = []

    def hold():
        with controller.slot():
            acquired.set()
            time.sleep(0.2)

    def waiter():
        acquired.wait(timeout=2)
        start = time.monotonic()
        with controller.slot():
            outcome.append(time.monotonic() - start)

    first = threading.Thread(target=hold)
    second = threading.Thread(target=waiter)
    first.start()
    second.start()
    first.join(timeout=5)
    second.join(timeout=5)

    assert outcome and 0.1 <= outcome[0] < 2.0  # waited for release, no 429


def test_queue_expiry_raises_429_with_retry_after():
    controller = AdmissionController(max_concurrent=1, queue_timeout_seconds=0.2)
    entered = threading.Event()
    release = threading.Event()
    errors = []

    def hold():
        with controller.slot():
            entered.set()
            release.wait(timeout=5)

    def waiter():
        entered.wait(timeout=2)
        start = time.monotonic()
        try:
            with controller.slot():
                pass
        except AdmissionRejectedError as exc:
            errors.append((time.monotonic() - start, exc))

    first = threading.Thread(target=hold)
    second = threading.Thread(target=waiter)
    first.start()
    second.start()
    assert entered.wait(timeout=2)
    second.join(timeout=5)
    release.set()
    first.join(timeout=5)

    assert len(errors) == 1
    elapsed, exc = errors[0]
    assert 0.15 <= elapsed < 2.0  # waited about the queue bound
    assert exc.retry_after == 1  # ceil(0.2) = 1, floored at 1


def test_zero_queue_timeout_rejects_immediately_when_busy():
    controller = AdmissionController(max_concurrent=1, queue_timeout_seconds=0.0)
    with controller.slot():
        start = time.monotonic()
        with pytest.raises(AdmissionRejectedError):
            with controller.slot():
                pass
        assert time.monotonic() - start < 0.5


def test_release_happens_on_success_and_every_failure():
    controller = AdmissionController(max_concurrent=2, queue_timeout_seconds=0.5)

    with controller.slot():
        pass
    with pytest.raises(RuntimeError):
        with controller.slot():
            raise RuntimeError("boom")
    with pytest.raises(ValueError):
        with controller.slot():
            raise ValueError("boom")

    # All permits returned: exactly max_concurrent non-blocking acquires succeed.
    acquired = 0
    while controller._semaphore.acquire(blocking=False):
        acquired += 1
    assert acquired == 2
    for _ in range(acquired):
        controller._semaphore.release()


def test_bounded_semaphore_forbids_over_release():
    controller = AdmissionController(max_concurrent=1, queue_timeout_seconds=0.5)
    with controller.slot():
        pass
    with pytest.raises(ValueError):
        controller._semaphore.release()  # release without acquire


# ---------------------------------------------------------------------------
# Provider selection (construction only — hosted providers are never called)
# ---------------------------------------------------------------------------

CANARY_KEY = "sk-canary-7f3d9e2b-secret"


def _openai_cfg(**overrides):
    from app.config import Settings

    params = {
        "LLM_PROVIDER": "openai-compatible",
        "LLM_MODEL": "hosted-chat-model",
        "LLM_BASE_URL": "https://llm.invalid/v1",
        "LLM_API_KEY": CANARY_KEY,
        "LLM_TEMPERATURE": 0.0,
        "LLM_MAX_TOKENS": 1024,
        "LLM_REQUEST_TIMEOUT_SECONDS": 30,
    }
    params.update(overrides)
    return Settings(_env_file=None, **params)


def test_default_provider_builds_chat_ollama_with_timeout():
    from langchain_ollama import ChatOllama

    from app.config import Settings
    from app.services.llm_service import build_chat_model

    cfg = Settings(
        _env_file=None,
        LLM_MODEL="qwen2.5:7b",
        LLM_BASE_URL="http://ollama:11434",
        LLM_NUM_CTX=8192,
        LLM_MAX_TOKENS=2048,
        LLM_REQUEST_TIMEOUT_SECONDS=45,
    )
    model = build_chat_model(cfg)

    assert isinstance(model, ChatOllama)
    assert model.model == "qwen2.5:7b"
    assert model.base_url == "http://ollama:11434"
    assert model.num_ctx == 8192
    assert model.num_predict == 2048
    assert model.temperature == 0.0
    # Per-attempt client timeout comes from settings; SDK has no retry loop.
    assert model.sync_client_kwargs["timeout"] == 45


def test_openai_compatible_provider_builds_chat_openai_without_calls():
    from langchain_openai import ChatOpenAI

    from app.services.llm_service import build_chat_model

    model = build_chat_model(_openai_cfg())

    assert isinstance(model, ChatOpenAI)
    assert model.model_name == "hosted-chat-model"
    assert model.openai_api_base == "https://llm.invalid/v1"
    assert model.temperature == 0.0
    assert model.max_tokens == 1024
    assert model.request_timeout == 30
    # SDK retries are disabled: the shared wrapper owns retry policy.
    assert model.max_retries == 0
    # The key is stored masked and never appears in repr.
    assert model.openai_api_key.get_secret_value() == CANARY_KEY
    assert CANARY_KEY not in repr(model)


def test_provider_factory_never_logs_secret(caplog):
    from app.services.llm_service import build_chat_model

    with caplog.at_level("INFO"):
        build_chat_model(_openai_cfg())
    log_text = "\n".join(record.getMessage() for record in caplog.records)
    assert CANARY_KEY not in log_text
    assert "hosted-chat-model" in log_text  # metadata logging still works


def test_settings_repr_never_contains_api_key():
    cfg = _openai_cfg()
    assert CANARY_KEY not in repr(cfg)
    assert CANARY_KEY not in str(cfg)


def test_both_adapters_produce_structured_output_runnables():
    """Structured output must construct for both providers (no invocation)."""
    from langchain_core.runnables import Runnable

    from app.config import Settings
    from app.models.schemas import AnswerDraft
    from app.services.llm_service import build_chat_model

    for cfg in (Settings(_env_file=None), _openai_cfg()):
        model = build_chat_model(cfg)
        runnable = model.with_structured_output(AnswerDraft)
        assert isinstance(runnable, Runnable)


def test_llm_service_default_model_comes_from_factory():
    from langchain_ollama import ChatOllama

    from app.services.llm_service import LLMService

    service = LLMService()  # no injected fake -> factory default (ollama)
    assert isinstance(service.llm, ChatOllama)


# ---------------------------------------------------------------------------
# Question route admission wiring (synchronous route, threadpool-safe limiter)
# ---------------------------------------------------------------------------


def _route_app(monkeypatch, controller, answer_impl):
    from fastapi import FastAPI

    import app.api.questions as questions_module
    from app.api.errors import register_error_handlers
    from app.services.job_store import get_job_store

    monkeypatch.setattr(questions_module, "get_qa_admission", lambda: controller)
    monkeypatch.setattr(questions_module, "answer_question", answer_impl)

    app = FastAPI()
    register_error_handlers(app)
    app.include_router(questions_module.router)

    class _JobStore:
        def resolve_queryable_run(self, doc_id, *, current_fingerprint):
            return "run-1"

    app.dependency_overrides[get_job_store] = lambda: _JobStore()
    return app


def test_question_route_returns_429_when_no_permit_available(monkeypatch):
    from fastapi.testclient import TestClient

    controller = AdmissionController(max_concurrent=1, queue_timeout_seconds=0.05)

    def answer_impl(**kwargs):
        raise AssertionError("answer_question must not run without a permit")

    app = _route_app(monkeypatch, controller, answer_impl)
    assert controller._semaphore.acquire(blocking=False)  # hold the only permit
    try:
        response = TestClient(app).post("/questions/d1/ask", json={"question": "q"})
    finally:
        controller._semaphore.release()

    assert response.status_code == 429
    body = response.json()
    assert body["error"]["code"] == "ADMISSION_REJECTED"
    assert body["error"]["retryable"] is True
    assert response.headers["Retry-After"] == "1"


def test_question_route_releases_permit_on_success(monkeypatch):
    from fastapi.testclient import TestClient

    from app.models.schemas import NOT_FOUND_ANSWER, AnswerResponse

    controller = AdmissionController(max_concurrent=1, queue_timeout_seconds=0.05)
    calls = []

    def answer_impl(**kwargs):
        calls.append(kwargs["question"])
        # Valid not-found shape: found=false with zero citations.
        return AnswerResponse(answer=NOT_FOUND_ANSWER, found=False, citations=[])

    app = _route_app(monkeypatch, controller, answer_impl)
    client = TestClient(app)
    assert client.post("/questions/d1/ask", json={"question": "q1"}).status_code == 200
    assert calls == ["q1"]
    # Permit returned: a second request is admitted immediately.
    assert client.post("/questions/d1/ask", json={"question": "q2"}).status_code == 200
    assert calls == ["q1", "q2"]


def test_question_route_releases_permit_on_failure(monkeypatch):
    from fastapi.testclient import TestClient

    controller = AdmissionController(max_concurrent=1, queue_timeout_seconds=0.05)

    def boom_impl(**kwargs):
        raise RuntimeError("provider exploded")

    app = _route_app(monkeypatch, controller, boom_impl)
    client = TestClient(app, raise_server_exceptions=False)
    response = client.post("/questions/d1/ask", json={"question": "q"})
    assert response.status_code == 500

    # The failure released the permit: the next request is admitted (and
    # would run answer_question — it fails again, but never with a 429).
    response = client.post("/questions/d1/ask", json={"question": "q"})
    assert response.status_code == 500
    assert response.json()["error"]["code"] != "ADMISSION_REJECTED"
