"""Qdrant vector store operations: collection management, run-scoped upsert, hybrid search."""

import math
import uuid
import logging
from typing import Callable, Optional, TypeVar

from qdrant_client import QdrantClient
from qdrant_client.models import (
    PointStruct,
    SparseVector,
    VectorParams,
    SparseVectorParams,
    SparseIndexParams,
    Modifier,
    Distance,
    Filter,
    FieldCondition,
    MatchValue,
    PayloadSchemaType,
    Prefetch,
    Fusion,
    FusionQuery,
)

from app.api.errors import EmbeddingOutputInvalidError, IndexConfigChangedError
from app.config import settings
from app.services.reliability import Deadline, RetryPolicy, call_with_retry

logger = logging.getLogger(__name__)

T = TypeVar("T")

_FUSIONS = {"rrf": Fusion.RRF, "dbsf": Fusion.DBSF}

# Every filterable field used by run-scoped queries must be indexed.
_PAYLOAD_INDEXES = ("doc_id", "run_id")


def _qdrant_stage_deadline(policy: RetryPolicy) -> Deadline:
    """Bounded stage budget: every attempt's client timeout plus max delays."""
    seconds = (
        settings.qdrant_timeout_seconds * policy.max_attempts
        + policy.max_delay_seconds * (policy.max_attempts - 1)
    )
    return Deadline(seconds)


def _validate_dense_vector(vector: list[float], label: str) -> None:
    """Reject wrong-dimension or non-finite dense vectors before any Qdrant call."""
    if len(vector) != settings.embedding_dim:
        raise EmbeddingOutputInvalidError(
            f"Dense vector ({label}) has dimension {len(vector)}, "
            f"expected {settings.embedding_dim}"
        )
    if not all(math.isfinite(component) for component in vector):
        raise EmbeddingOutputInvalidError(
            f"Dense vector ({label}) contains non-finite components"
        )


def _validate_sparse_vector(vector: SparseVector, label: str) -> None:
    """Reject misaligned/negative/non-finite sparse vectors before any Qdrant call."""
    indices = list(vector.indices)
    values = list(vector.values)
    if len(indices) != len(values):
        raise EmbeddingOutputInvalidError(
            f"Sparse vector ({label}) has {len(indices)} indices "
            f"but {len(values)} values"
        )
    if any(not isinstance(i, int) or i < 0 for i in indices):
        raise EmbeddingOutputInvalidError(
            f"Sparse vector ({label}) has a negative index"
        )
    if not all(math.isfinite(v) for v in values):
        raise EmbeddingOutputInvalidError(
            f"Sparse vector ({label}) contains non-finite values"
        )


def _resolve_fusion(method: str) -> Fusion:
    """Map FUSION_METHOD config to Qdrant fusion.

    Unknown values are a configuration error, never a silent fallback:
    Settings validates FUSION_METHOD at startup, so an unknown value here
    means the settings contract was bypassed.
    """
    try:
        return _FUSIONS[method.lower()]
    except KeyError:
        raise ValueError(
            f"Unsupported FUSION_METHOD {method!r}; expected one of {sorted(_FUSIONS)}"
        ) from None


def point_id_for(doc_id: str, run_id: str, chunk_index: int) -> str:
    """Deterministic point ID: independent attempts can never overwrite each other."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:{run_id}:{chunk_index}"))


def _validate_collection_info(
    info,
    *,
    collection: str,
    embedding_dim: int,
    sparse_idf_modifier: bool,
) -> None:
    """Validate dense/sparse configuration and required payload indexes.

    Shared by startup initialization and the read-only readiness probe, so
    both enforce exactly the same compatibility contract.
    """
    dense_cfg = (info.config.params.vectors or {}).get("dense")
    if dense_cfg is None or dense_cfg.size != embedding_dim:
        actual = None if dense_cfg is None else dense_cfg.size
        raise IndexConfigChangedError(
            f"Collection '{collection}' dense dimension is {actual}, "
            f"but EMBEDDING_DIM={embedding_dim}. Recreate the collection "
            f"and re-index documents (never delete developer volumes without approval)."
        )
    if dense_cfg.distance != Distance.COSINE:
        raise IndexConfigChangedError(
            f"Collection '{collection}' dense distance is {dense_cfg.distance}, "
            f"expected cosine. Recreate the collection and re-index documents."
        )

    sparse_cfg = (info.config.params.sparse_vectors or {}).get("sparse")
    current = getattr(sparse_cfg, "modifier", None)
    expected = Modifier.IDF if sparse_idf_modifier else None
    if current != expected:
        raise IndexConfigChangedError(
            f"Collection '{collection}' sparse modifier is {current}, "
            f"but config expects {expected}. Recreate the collection and "
            f"re-index documents, or sparse (BM25) scoring will be wrong."
        )

    schema = info.payload_schema or {}
    missing = [field for field in _PAYLOAD_INDEXES if field not in schema]
    if missing:
        raise IndexConfigChangedError(
            f"Collection '{collection}' is missing required payload indexes: "
            f"{', '.join(missing)}. Recreate the collection and re-index documents."
        )


class VectorStore:
    """Manages Qdrant collection and operations for document fragments."""

    def __init__(
        self,
        url: str | None = None,
        collection: str | None = None,
        timeout: float | None = None,
    ):
        self.client = QdrantClient(
            url=url or settings.qdrant_url,
            timeout=timeout if timeout is not None else settings.qdrant_timeout_seconds,
        )
        self.collection = collection or settings.qdrant_collection

    # ------------------------------------------------------------------
    # Storage-call boundary
    # ------------------------------------------------------------------

    def _call(self, fn: Callable[[], T], *, deadline: Deadline | None = None) -> T:
        """Route one Qdrant client call through the shared retry/deadline policy.

        Every storage boundary (collection list/create/get, payload indexes,
        upsert, count, delete, scroll, query) goes through here so transient
        transport failures retry with the Qdrant stage budget while
        deterministic client/validation errors propagate immediately. Callers
        running several calls as ONE logical operation (collection init, a
        multi-batch upsert, a paginated scroll) pass a single shared deadline
        so the batches do not each get a fresh full budget.
        """
        policy = RetryPolicy.from_settings()
        return call_with_retry(
            fn,
            policy=policy,
            deadline=deadline if deadline is not None else _qdrant_stage_deadline(policy),
        )

    # ------------------------------------------------------------------
    # Collection management
    # ------------------------------------------------------------------

    def ensure_collection(self) -> None:
        """Create the collection if missing; otherwise validate compatibility.

        Payload indexes for every filter field are ensured idempotently in both
        branches. An existing collection whose dense/sparse configuration does
        not match the current settings is rejected with an actionable error —
        silently querying it would return vectors from another configuration.
        All client calls share one logical-operation deadline.
        """
        deadline = _qdrant_stage_deadline(RetryPolicy.from_settings())
        collections = [
            c.name
            for c in self._call(lambda: self.client.get_collections(), deadline=deadline).collections
        ]
        if self.collection not in collections:
            logger.info(f"Creating collection '{self.collection}'")
            self._call(
                lambda: self.client.create_collection(
                    collection_name=self.collection,
                    vectors_config={
                        "dense": VectorParams(
                            size=settings.embedding_dim,
                            distance=Distance.COSINE,
                        )
                    },
                    sparse_vectors_config={
                        # Qdrant/bm25 (FastEmbed) emits TF-only weights and expects
                        # Qdrant to apply IDF from collection statistics at query time.
                        "sparse": SparseVectorParams(
                            index=SparseIndexParams(on_disk=False),
                            modifier=Modifier.IDF if settings.sparse_idf_modifier else None,
                        )
                    },
                ),
                deadline=deadline,
            )
        self._ensure_payload_indexes(deadline=deadline)
        self._validate_collection(deadline=deadline)

    def _ensure_payload_indexes(self, *, deadline: Deadline | None = None) -> None:
        for field in _PAYLOAD_INDEXES:
            self._call(
                lambda field=field: self.client.create_payload_index(
                    collection_name=self.collection,
                    field_name=field,
                    field_schema=PayloadSchemaType.KEYWORD,
                ),
                deadline=deadline,
            )

    def _validate_collection(self, *, deadline: Deadline | None = None) -> None:
        """Fail fast when the existing collection cannot hold current vectors."""
        info = self._call(
            lambda: self.client.get_collection(self.collection), deadline=deadline
        )
        _validate_collection_info(
            info,
            collection=self.collection,
            embedding_dim=settings.embedding_dim,
            sparse_idf_modifier=settings.sparse_idf_modifier,
        )

    def check_index_compatibility(
        self,
        *,
        embedding_dim: int | None = None,
        sparse_idf_modifier: bool | None = None,
    ) -> None:
        """Read-only readiness probe: the configured collection must exist with
        compatible dense/sparse configuration and the required payload indexes.

        Never creates or mutates anything — initialization belongs to startup.
        A missing collection surfaces as the client's 404; an incompatible one
        as IndexConfigChangedError; both fail readiness closed.
        """
        info = self._call(lambda: self.client.get_collection(self.collection))
        _validate_collection_info(
            info,
            collection=self.collection,
            embedding_dim=(
                settings.embedding_dim if embedding_dim is None else embedding_dim
            ),
            sparse_idf_modifier=(
                settings.sparse_idf_modifier
                if sparse_idf_modifier is None
                else sparse_idf_modifier
            ),
        )

    # ------------------------------------------------------------------
    # Run-scoped upsert / count / delete
    # ------------------------------------------------------------------

    def upsert_run_chunks(
        self,
        *,
        doc_id: str,
        run_id: str,
        chunks: list[dict],
        dense_vectors: list[list[float]],
        sparse_vectors: list[SparseVector],
        source_sha256: str,
        index_fingerprint: str,
        batch_size: int = 100,
    ) -> None:
        """Insert chunk points for one indexing run.

        Point IDs are deterministic per (doc_id, run_id, chunk_index); payloads
        carry the required fields plus run provenance (run_id, source hash,
        index fingerprint, OCR flag). Input vectors are validated BEFORE any
        point is written: a partial upsert of malformed vectors is worse than
        a failed run.
        """
        if not (len(chunks) == len(dense_vectors) == len(sparse_vectors)):
            raise EmbeddingOutputInvalidError(
                f"Upsert input counts differ: {len(chunks)} chunks, "
                f"{len(dense_vectors)} dense vectors, "
                f"{len(sparse_vectors)} sparse vectors"
            )
        for position, (dense, sparse) in enumerate(zip(dense_vectors, sparse_vectors)):
            _validate_dense_vector(dense, f"chunk {position}")
            _validate_sparse_vector(sparse, f"chunk {position}")

        points = []
        for chunk, dense, sparse in zip(chunks, dense_vectors, sparse_vectors):
            points.append(
                PointStruct(
                    id=point_id_for(doc_id, run_id, chunk["chunk_index"]),
                    vector={"dense": dense, "sparse": sparse},
                    payload={
                        "doc_id": doc_id,
                        "doc_title": chunk["doc_title"],
                        "chunk_index": chunk["chunk_index"],
                        "page_from": chunk["page_from"],
                        "page_to": chunk["page_to"],
                        "section": chunk["section"],
                        "text": chunk["text"],
                        "char_start": chunk["char_start"],
                        "char_end": chunk["char_end"],
                        "run_id": run_id,
                        "source_sha256": source_sha256,
                        "index_fingerprint": index_fingerprint,
                        "ocr_used": bool(chunk.get("ocr_used", False)),
                    },
                )
            )

        # One logical operation: all batches share a single deadline so a
        # multi-batch upsert cannot multiply the stage budget. Deterministic
        # point IDs keep a retried batch idempotent.
        deadline = _qdrant_stage_deadline(RetryPolicy.from_settings())
        for start in range(0, len(points), batch_size):
            batch = points[start : start + batch_size]
            self._call(
                lambda batch=batch: self.client.upsert(
                    collection_name=self.collection, points=batch
                ),
                deadline=deadline,
            )

        logger.info(
            f"Upserted {len(points)} points for doc_id={doc_id} run_id={run_id} "
            f"into '{self.collection}'"
        )

    def count_run_points(self, *, doc_id: str, run_id: str) -> int:
        """Exact point count for one run — the publication precondition."""
        result = self._call(
            lambda: self.client.count(
                collection_name=self.collection,
                count_filter=Filter(
                    must=[
                        FieldCondition(key="doc_id", match=MatchValue(value=doc_id)),
                        FieldCondition(key="run_id", match=MatchValue(value=run_id)),
                    ]
                ),
                exact=True,
            )
        )
        return result.count

    def delete_run(self, *, doc_id: str, run_id: str) -> None:
        """Delete one run's points. The filter ALWAYS contains both doc_id and
        run_id so a failed attempt can never touch a sibling run or a
        neighboring document."""
        self._call(
            lambda: self.client.delete(
                collection_name=self.collection,
                points_selector=Filter(
                    must=[
                        FieldCondition(key="doc_id", match=MatchValue(value=doc_id)),
                        FieldCondition(key="run_id", match=MatchValue(value=run_id)),
                    ]
                ),
            )
        )
        logger.info(f"Deleted points for doc_id={doc_id} run_id={run_id}")

    # ------------------------------------------------------------------
    # Hybrid search
    # ------------------------------------------------------------------

    def hybrid_search(
        self,
        doc_id: str,
        run_id: str,
        dense_query: list[float],
        sparse_query: SparseVector,
        limit: Optional[int] = None,
    ) -> list[dict]:
        """
        Perform hybrid search (dense + sparse with RRF fusion) for one accepted run.

        Returns the list of candidate payload dicts after fusion, in fused
        score order (capped at `limit`). Both doc_id and run_id filters are
        mandatory so a non-accepted run can never leak into answers. Query
        vectors are validated before the Qdrant call. The Qdrant call itself
        goes through the shared retry/deadline wrapper (real qdrant-client
        transport failures retry; validation and client errors never do).
        """
        _validate_dense_vector(dense_query, "query")
        _validate_sparse_vector(sparse_query, "query")

        doc_filter = Filter(
            must=[
                FieldCondition(key="doc_id", match=MatchValue(value=doc_id)),
                FieldCondition(key="run_id", match=MatchValue(value=run_id)),
            ]
        )

        dense_limit = settings.dense_search_limit
        sparse_limit = settings.sparse_search_limit
        fused_limit = limit or settings.reranker_top_k

        fusion = _resolve_fusion(settings.fusion_method)

        result = self._call(
            lambda: self.client.query_points(
                collection_name=self.collection,
                prefetch=[
                    Prefetch(
                        query=dense_query,
                        using="dense",
                        limit=dense_limit,
                        filter=doc_filter,
                    ),
                    Prefetch(
                        query=sparse_query,
                        using="sparse",
                        limit=sparse_limit,
                        filter=doc_filter,
                    ),
                ],
                limit=fused_limit,
                with_payload=True,
                query=FusionQuery(fusion=fusion),
            )
        )

        candidates = []
        for point in result.points:
            payload = point.payload or {}
            payload["_score"] = point.score
            candidates.append(payload)

        logger.info(
            f"Hybrid search for doc_id={doc_id}: "
            f"dense_limit={dense_limit}, sparse_limit={sparse_limit}, "
            f"fused_results={len(candidates)}"
        )
        return candidates

    def branch_diagnostics(
        self,
        doc_id: str,
        run_id: str,
        dense_query: list[float],
        sparse_query: SparseVector,
    ) -> dict:
        """
        Run each search branch separately to report actual per-branch hits.

        Qdrant's fused query does not expose branch-level results, so when
        the client asks for diagnostics we issue one lightweight query per
        branch (no payload, no vectors) and compute hits / overlap / top
        scores. Only called on explicit debug requests.

        Returns:
            dense_hits, sparse_hits, overlap,
            dense_top_score, sparse_top_score,
            dense_chunk_ids, sparse_chunk_ids (chunk_index per hit, score order;
            hits whose payload lacks an integer chunk_index are counted but
            skipped from the ID lists)

        Note: filtered branches return every filtered candidate with no score
        floor (verified on Qdrant 1.12.1), so counts include zero-score
        candidates; the top scores carry the relevance signal.
        """
        doc_filter = Filter(
            must=[
                FieldCondition(key="doc_id", match=MatchValue(value=doc_id)),
                FieldCondition(key="run_id", match=MatchValue(value=run_id)),
            ]
        )

        def _branch(query, using: str) -> list:
            res = self._call(
                lambda: self.client.query_points(
                    collection_name=self.collection,
                    query=query,
                    using=using,
                    limit=settings.dense_search_limit if using == "dense" else settings.sparse_search_limit,
                    query_filter=doc_filter,
                    with_payload=["chunk_index"],
                    with_vectors=False,
                )
            )
            return [
                (p.id, p.score, (p.payload or {}).get("chunk_index"))
                for p in res.points
            ]

        dense = _branch(dense_query, "dense")
        sparse = _branch(sparse_query, "sparse")

        dense_ids = {i for i, _, _ in dense}
        sparse_ids = {i for i, _, _ in sparse}

        return {
            "dense_hits": len(dense),
            "sparse_hits": len(sparse),
            "overlap": len(dense_ids & sparse_ids),
            "dense_top_score": float(dense[0][1]) if dense else None,
            "sparse_top_score": float(sparse[0][1]) if sparse else None,
            "dense_chunk_ids": [ci for _, _, ci in dense if isinstance(ci, int)],
            "sparse_chunk_ids": [ci for _, _, ci in sparse if isinstance(ci, int)],
        }

    # ------------------------------------------------------------------
    # Document listing
    # ------------------------------------------------------------------

    def get_document_ids(self) -> list[str]:
        """Scroll through the collection and return unique doc_ids.

        One logical operation: all pages share a single deadline."""
        doc_ids = set()
        offset = None
        deadline = _qdrant_stage_deadline(RetryPolicy.from_settings())
        while True:
            result = self._call(
                lambda offset=offset: self.client.scroll(
                    collection_name=self.collection,
                    limit=100,
                    offset=offset,
                    with_payload=["doc_id"],
                    with_vectors=False,
                ),
                deadline=deadline,
            )
            points, next_offset = result
            if not points:
                break
            for p in points:
                if p.payload and "doc_id" in p.payload:
                    doc_ids.add(p.payload["doc_id"])
            if next_offset is None:
                break
            offset = next_offset
        return list(doc_ids)


# Singleton instance
vector_store = VectorStore()
