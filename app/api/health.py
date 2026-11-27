"""Liveness and readiness endpoints.

Liveness (/health/live) has no dependencies: it answers as long as the
process serves HTTP, so orchestrators never restart the service for a
dependency outage. Readiness (/health/ready) aggregates named dependency
checks — Redis, Qdrant, loaded local models, LLM provider metadata — that
run concurrently, each bounded by a per-check timeout. Readiness never
generates text, never loads a model on demand, and never calls hosted
providers; component details carry author-controlled strings or exception
type names only, never messages/URLs/credentials.
"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from typing import Callable

import httpx
from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["health"])

PER_CHECK_TIMEOUT_SECONDS = 2.0
READINESS_RETRY_AFTER = "5"


class ComponentNotReady(Exception):
    """A readiness component failure with an author-controlled safe detail."""


def build_readiness_checker(
    checks: dict[str, Callable[[], None]],
    per_check_timeout: float = PER_CHECK_TIMEOUT_SECONDS,
) -> Callable[[], tuple[bool, dict]]:
    """Compose named checks into one bounded concurrent readiness probe.

    Each check is a zero-arg callable that returns None when healthy and
    raises otherwise. The aggregate waits at most per_check_timeout for the
    whole set (a shared deadline, not per-check serial waits).
    """

    def run_check(fn: Callable[[], None]) -> dict:
        try:
            fn()
        except ComponentNotReady as exc:
            return {"ok": False, "detail": str(exc)}
        except Exception as exc:
            # Type name only: messages can carry URLs, credentials, payloads.
            return {"ok": False, "detail": type(exc).__name__}
        return {"ok": True}

    def checker() -> tuple[bool, dict]:
        pool = ThreadPoolExecutor(max_workers=max(1, len(checks)))
        try:
            futures = {name: pool.submit(run_check, fn) for name, fn in checks.items()}
            components = {}
            deadline = time.monotonic() + per_check_timeout
            for name, future in futures.items():
                remaining = max(0.0, deadline - time.monotonic())
                try:
                    components[name] = future.result(timeout=remaining)
                except FutureTimeoutError:
                    components[name] = {"ok": False, "detail": "timeout"}
        finally:
            # Do not wait for a hung check thread; client-side timeouts bound
            # the real checks, and the response is already determined.
            pool.shutdown(wait=False)
        return all(c["ok"] for c in components.values()), components

    return checker


def _default_http_get(url: str, timeout: float):
    return httpx.get(url, timeout=timeout)


def default_readiness_checks(
    cfg=None, *, http_get: Callable | None = None, vector_store_factory: Callable | None = None
) -> dict:
    """The production check set: Redis/Qdrant/model metadata/LLM metadata.

    The Qdrant check is a read-only compatibility probe of the CONFIGURED
    collection (dense/sparse config + payload indexes): a reachable but
    missing or incompatible index is not ready. It never creates or mutates
    a collection — initialization belongs to startup. The LLM probe is
    metadata-only: Ollama's /api/tags (never generation), or a
    configuration-presence check for openai-compatible providers — hosted
    endpoints are never called by health checks. ``http_get`` is the test
    seam for the Ollama probe, ``vector_store_factory`` the seam for the
    Qdrant probe.
    """
    if cfg is None:
        from app.config import settings as cfg
    if http_get is None:
        http_get = _default_http_get
    if vector_store_factory is None:
        from app.services.vector_store import VectorStore

        vector_store_factory = VectorStore

    def check_redis() -> None:
        import redis

        client = redis.Redis.from_url(
            cfg.redis_url,
            socket_timeout=PER_CHECK_TIMEOUT_SECONDS,
            socket_connect_timeout=PER_CHECK_TIMEOUT_SECONDS,
        )
        try:
            client.ping()
        finally:
            client.close()

    def check_qdrant() -> None:
        store = vector_store_factory(
            url=cfg.qdrant_url,
            collection=cfg.qdrant_collection,
            timeout=min(PER_CHECK_TIMEOUT_SECONDS, cfg.qdrant_timeout_seconds),
        )
        store.check_index_compatibility(
            embedding_dim=cfg.embedding_dim,
            sparse_idf_modifier=cfg.sparse_idf_modifier,
        )

    def check_models() -> None:
        from app.services.reranker import reranker
        from app.services.search import embedding_service
        from app.services.sparse_encoder import sparse_encoder

        missing = [
            name
            for name, service in (
                ("embedding", embedding_service),
                ("sparse", sparse_encoder),
                ("reranker", reranker),
            )
            if not service.loaded
        ]
        if missing:
            raise ComponentNotReady("models_not_loaded:" + ",".join(missing))

    def check_llm() -> None:
        if cfg.llm_provider == "openai-compatible":
            # Config-presence only; the hosted provider is never called.
            if not cfg.llm_api_key.get_secret_value():
                raise ComponentNotReady("api_key_missing")
            return
        response = http_get(f"{cfg.llm_base_url}/api/tags", PER_CHECK_TIMEOUT_SECONDS)
        if response.status_code != 200:
            raise ComponentNotReady(f"tags_http_{response.status_code}")
        names = {m.get("name") for m in response.json().get("models", [])}
        # Ollama reports untagged pulls with the implicit :latest suffix.
        if cfg.llm_model not in names and f"{cfg.llm_model}:latest" not in names:
            raise ComponentNotReady("model_not_pulled")

    return {
        "redis": check_redis,
        "qdrant": check_qdrant,
        "models": check_models,
        "llm": check_llm,
    }


def get_readiness_checker() -> Callable[[], tuple[bool, dict]]:
    """FastAPI dependency: the production readiness checker (override in tests)."""
    return build_readiness_checker(default_readiness_checks())


@router.get("/health/live")
def liveness():
    """Process liveness: no dependency calls, ever."""
    return {"status": "ok"}


@router.get("/health/ready")
def readiness(checker=Depends(get_readiness_checker)):
    """Aggregate dependency readiness with per-component status."""
    ok, components = checker()
    if ok:
        return {"status": "ready", "components": components}
    return JSONResponse(
        status_code=503,
        content={"status": "not_ready", "components": components},
        headers={"Retry-After": READINESS_RETRY_AFTER},
    )
