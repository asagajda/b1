"""Shared reliability controls: retry/deadline wrapper and admission limiting.

One retry policy for every transient dependency failure. Classification is
conservative and pinned to the REAL exception classes of the installed
dependencies (see tests/unit/test_reliability.py): transport failures and
selected statuses (408/429/5xx) retry; client errors (401/403/404/422),
schema/validation failures, and every AppError never do.

The wrapper never sleeps beyond the remaining monotonic deadline. Exhausted
retryable failures map to 503 SERVICE_UNAVAILABLE; a deadline that cannot
accommodate the required wait maps to 504 DEADLINE_EXCEEDED. Logs carry
metadata only (attempt, exception type name, delay) — never exception
messages, which can contain prompts, URLs, or credentials.

This module must stay importable without qdrant/openai/ollama installed:
those imports are guarded so the fast test environment can use the wrapper
with httpx/redis alone.
"""

import logging
import math
import random
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from types import ModuleType
from typing import Callable, TypeVar, cast

import httpx
import redis.exceptions

from app.api.errors import (
    AdmissionRejectedError,
    AppError,
    DeadlineExceededError,
    ServiceUnavailableError,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")

# Statuses worth retrying across every HTTP-speaking dependency.
RETRYABLE_STATUSES = frozenset({408, 429, 500, 502, 503, 504})

# Guarded optional imports: absent packages simply never match. The
# declaration-first pattern keeps mypy happy without type: ignore comments.
_QdrantResponseHandling: type[Exception] | None
_QdrantUnexpectedResponse: type[Exception] | None
try:  # pragma: no cover - trivially environment-dependent
    from qdrant_client.http.exceptions import (
        ResponseHandlingException as _QdrantRHE,
        UnexpectedResponse as _QdrantUR,
    )

    _QdrantResponseHandling = _QdrantRHE
    _QdrantUnexpectedResponse = _QdrantUR
except ImportError:  # pragma: no cover
    _QdrantResponseHandling = None
    _QdrantUnexpectedResponse = None

_openai: ModuleType | None
try:  # pragma: no cover
    import openai as _openai_module

    _openai = _openai_module
except ImportError:  # pragma: no cover
    _openai = None

_ollama: ModuleType | None
try:  # pragma: no cover
    import ollama as _ollama_module

    _ollama = _ollama_module
except ImportError:  # pragma: no cover
    _ollama = None


@dataclass(frozen=True)
class RetryPolicy:
    """Bounded retry budget: at most max_attempts, exponential full jitter."""

    max_attempts: int = 3
    base_delay_seconds: float = 0.5
    max_delay_seconds: float = 4.0

    @classmethod
    def from_settings(cls) -> "RetryPolicy":
        from app.config import settings

        return cls(
            max_attempts=settings.retry_max_attempts,
            base_delay_seconds=settings.retry_base_delay_seconds,
            max_delay_seconds=settings.retry_max_delay_seconds,
        )


class Deadline:
    """Monotonic time budget; remaining() can go negative once expired."""

    def __init__(self, seconds: float, *, now: Callable[[], float] = time.monotonic):
        self._now = now
        self._expires_at = now() + seconds

    def remaining(self) -> float:
        return self._expires_at - self._now()


def is_retryable(exc: BaseException) -> bool:
    """Classify a failure against the real dependency exception contracts.

    Unknown exceptions default to non-retryable: a deterministic failure
    retried is a latency bug, an availability failure not retried is visible
    as a 503 either way.
    """
    if isinstance(exc, AppError):
        return False  # our deterministic public contract errors
    if isinstance(exc, httpx.TransportError):
        # ConnectTimeout/ReadTimeout/ConnectError/ReadError/PoolTimeout/...
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in RETRYABLE_STATUSES
    if _QdrantResponseHandling is not None and isinstance(
        exc, _QdrantResponseHandling
    ):
        # qdrant-client wraps the underlying httpx transport error in .source
        # (attribute contract pinned by tests with real instances).
        source = cast(BaseException | None, getattr(exc, "source", None))
        return source is not None and is_retryable(source)
    if _QdrantUnexpectedResponse is not None and isinstance(
        exc, _QdrantUnexpectedResponse
    ):
        return getattr(exc, "status_code", None) in RETRYABLE_STATUSES
    if isinstance(
        exc, (redis.exceptions.ConnectionError, redis.exceptions.TimeoutError)
    ):
        return True
    if _openai is not None:
        if isinstance(exc, _openai.APIConnectionError):
            # Includes APITimeoutError.
            return True
        if isinstance(exc, _openai.APIStatusError):
            # 401/403/404/422 land here and are correctly not retryable.
            return exc.status_code in RETRYABLE_STATUSES
    if _ollama is not None:
        if isinstance(exc, _ollama.RequestError):
            return True  # transport-level (connection) failure
        if isinstance(exc, _ollama.ResponseError):
            return exc.status_code in RETRYABLE_STATUSES
    return False


def retry_after_seconds(exc: BaseException) -> float | None:
    """Extract a valid non-negative Retry-After header value, if present.

    Only numeric seconds are honored; HTTP-date forms and negative/garbage
    values are ignored (treated as absent).
    """
    headers = None
    if _QdrantUnexpectedResponse is not None and isinstance(
        exc, _QdrantUnexpectedResponse
    ):
        headers = getattr(exc, "headers", None)
    elif _openai is not None and isinstance(exc, _openai.APIStatusError):
        headers = exc.response.headers if exc.response is not None else None
    elif isinstance(exc, httpx.HTTPStatusError):
        headers = exc.response.headers
    if headers is None:
        return None
    raw = headers.get("retry-after")
    if raw is None:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if value >= 0 else None


def _backoff_delay(attempt: int, policy: RetryPolicy, uniform) -> float:
    """Full-jitter exponential backoff, capped at max_delay_seconds."""
    ceiling = min(
        policy.max_delay_seconds, policy.base_delay_seconds * (2 ** (attempt - 1))
    )
    return uniform(0.0, ceiling)


def call_with_retry(
    fn: Callable[..., T],
    *,
    policy: RetryPolicy,
    deadline: Deadline,
    pass_remaining: bool = False,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.monotonic,
    uniform: Callable[[float, float], float] = random.uniform,
) -> T:
    """Run fn with bounded retries against transient failures.

    - At most policy.max_attempts invocations.
    - The remaining budget is checked before EVERY invocation: once the
      deadline has expired no new attempt starts (504), even if a sleep
      landed exactly on the expiry instant.
    - With ``pass_remaining=True`` the operation is invoked as
      ``fn(remaining_seconds)`` so the caller can bound the attempt itself
      (e.g. the provider client timeout) by what is left of the budget —
      the wrapper cannot cancel synchronous work, so enforcement belongs
      at the client/provider boundary.
    - Non-retryable failures propagate unchanged after the first attempt.
    - A valid Retry-After replaces the backoff delay, but only when it fits
      within the remaining deadline; otherwise the operation fails 504
      without sleeping (the server's required wait cannot be honored).
    - A backoff delay larger than the remaining deadline fails 504 without
      sleeping — the wrapper never sleeps past the deadline.
    - Retryable failure on the final allowed attempt maps to 503.
    """
    attempt = 0
    while True:
        attempt += 1
        remaining_before = deadline.remaining()
        if remaining_before <= 0:
            logger.warning("deadline exceeded before attempt=%d", attempt)
            raise DeadlineExceededError()
        try:
            return fn(remaining_before) if pass_remaining else fn()
        except Exception as exc:
            retryable = is_retryable(exc)
            if not retryable:
                raise
            if attempt >= policy.max_attempts:
                logger.warning(
                    "retry exhausted: attempts=%d last_error=%s",
                    attempt,
                    type(exc).__name__,
                )
                raise ServiceUnavailableError() from exc

            server_hint = retry_after_seconds(exc)
            remaining = deadline.remaining()
            if server_hint is not None:
                if server_hint > remaining:
                    logger.warning(
                        "deadline exceeded: retry_after=%.3fs remaining=%.3fs error=%s",
                        server_hint,
                        remaining,
                        type(exc).__name__,
                    )
                    raise DeadlineExceededError() from exc
                delay = server_hint
            else:
                delay = _backoff_delay(attempt, policy, uniform)
                if delay > remaining:
                    logger.warning(
                        "deadline exceeded: backoff=%.3fs remaining=%.3fs error=%s",
                        delay,
                        remaining,
                        type(exc).__name__,
                    )
                    raise DeadlineExceededError() from exc
            logger.info(
                "retrying transient failure: attempt=%d next_in=%.3fs error=%s",
                attempt,
                delay,
                type(exc).__name__,
            )
            sleep(delay)


class AdmissionController:
    """Bounded synchronous concurrency limiter for the QA route.

    A threading.BoundedSemaphore is deliberate: the question route is a
    synchronous handler running in the threadpool, so the permit is acquired
    and released in the SAME worker thread — an async client disconnect or
    threadpool cancellation cannot release the limiter while the blocking
    work continues. Queue expiry maps to 429 with a Retry-After hint.
    """

    def __init__(self, *, max_concurrent: int, queue_timeout_seconds: float):
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")
        if queue_timeout_seconds < 0:
            raise ValueError("queue_timeout_seconds must be >= 0")
        self._semaphore = threading.BoundedSemaphore(max_concurrent)
        self._queue_timeout = queue_timeout_seconds
        self._retry_after = max(1, math.ceil(queue_timeout_seconds))

    @contextmanager
    def slot(self):
        acquired = self._semaphore.acquire(timeout=self._queue_timeout)
        if not acquired:
            raise AdmissionRejectedError(retry_after=self._retry_after)
        try:
            yield
        finally:
            self._semaphore.release()


_qa_admission: AdmissionController | None = None
_qa_admission_lock = threading.Lock()


def get_qa_admission() -> AdmissionController:
    """Process-wide QA limiter, built lazily from settings (double-checked)."""
    global _qa_admission
    if _qa_admission is None:
        with _qa_admission_lock:
            if _qa_admission is None:
                from app.config import settings

                _qa_admission = AdmissionController(
                    max_concurrent=settings.qa_max_concurrent,
                    queue_timeout_seconds=settings.qa_queue_timeout_seconds,
                )
    return _qa_admission
