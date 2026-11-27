"""Run-scoped Qdrant operations against a real server.

Catches: cross-attempt point overwrites, single-field cleanup deleting a
neighboring document, searches leaking non-accepted runs, missing payload
indexes, and silent collection-schema drift.
"""

import uuid

import pytest
from qdrant_client.models import (
    Distance,
    Modifier,
    PayloadSchemaType,
    SparseVector,
    SparseVectorParams,
    SparseIndexParams,
    VectorParams,
)

from app.api.errors import IndexConfigChangedError
from app.config import settings

pytestmark = pytest.mark.integration

DIM = settings.embedding_dim


def _chunk(doc_id: str, idx: int, text: str) -> dict:
    return {
        "doc_id": doc_id,
        "doc_title": "Test Doc",
        "chunk_index": idx,
        "page_from": 1,
        "page_to": 1,
        "section": "",
        "text": text,
        "char_start": idx * 100,
        "char_end": idx * 100 + len(text),
    }


def _dense(seed: int) -> list[float]:
    vec = [0.0] * DIM
    vec[seed % DIM] = 1.0
    return vec


def _sparse(seed: int) -> SparseVector:
    return SparseVector(indices=[seed % 1000 + 1], values=[1.0])


def _expected_point_id(doc_id: str, run_id: str, chunk_index: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:{run_id}:{chunk_index}"))


def _upsert_run(store, doc_id: str, run_id: str, texts: list[str], seed: int) -> None:
    chunks = [_chunk(doc_id, i, t) for i, t in enumerate(texts)]
    store.upsert_run_chunks(
        doc_id=doc_id,
        run_id=run_id,
        chunks=chunks,
        dense_vectors=[_dense(seed + i) for i in range(len(chunks))],
        sparse_vectors=[_sparse(seed + i) for i in range(len(chunks))],
        source_sha256="a" * 64,
        index_fingerprint="f" * 64,
    )


def test_two_runs_have_distinct_deterministic_point_ids(vector_store):
    doc_id = "doc-1"
    _upsert_run(vector_store, doc_id, "run-a", ["alpha text", "beta text"], seed=0)
    _upsert_run(vector_store, doc_id, "run-b", ["alpha text", "beta text"], seed=0)

    for run_id in ("run-a", "run-b"):
        for idx in range(2):
            point_id = _expected_point_id(doc_id, run_id, idx)
            found = vector_store.client.retrieve(
                collection_name=vector_store.collection, ids=[point_id], with_payload=True
            )
            assert len(found) == 1, f"missing deterministic point {point_id}"
            payload = found[0].payload
            assert payload["run_id"] == run_id
            assert payload["doc_id"] == doc_id
            assert payload["source_sha256"] == "a" * 64
            assert payload["index_fingerprint"] == "f" * 64
            assert payload["ocr_used"] is False

    assert vector_store.count_run_points(doc_id=doc_id, run_id="run-a") == 2
    assert vector_store.count_run_points(doc_id=doc_id, run_id="run-b") == 2


def test_delete_run_leaves_sibling_run_and_neighbor_document(vector_store):
    _upsert_run(vector_store, "doc-1", "run-a", ["one", "two", "three"], seed=0)
    _upsert_run(vector_store, "doc-1", "run-b", ["four", "five"], seed=10)
    _upsert_run(vector_store, "doc-2", "run-c", ["six", "seven"], seed=20)

    vector_store.delete_run(doc_id="doc-1", run_id="run-a")

    assert vector_store.count_run_points(doc_id="doc-1", run_id="run-a") == 0
    assert vector_store.count_run_points(doc_id="doc-1", run_id="run-b") == 2
    assert vector_store.count_run_points(doc_id="doc-2", run_id="run-c") == 2


def test_hybrid_search_returns_only_the_requested_run(vector_store):
    # Identical text in both runs: only the run filter can keep them apart.
    _upsert_run(vector_store, "doc-1", "run-a", ["shared clause text"], seed=0)
    _upsert_run(vector_store, "doc-1", "run-b", ["shared clause text"], seed=0)

    results = vector_store.hybrid_search(
        doc_id="doc-1",
        run_id="run-a",
        dense_query=_dense(0),
        sparse_query=_sparse(0),
        limit=10,
    )

    assert results, "expected at least one hit for the accepted run"
    assert all(r["run_id"] == "run-a" for r in results)


def test_payload_indexes_cover_doc_and_run(vector_store):
    schema = vector_store.client.get_collection(vector_store.collection).payload_schema
    assert schema["doc_id"].data_type == PayloadSchemaType.KEYWORD
    assert schema["run_id"].data_type == PayloadSchemaType.KEYWORD


def test_ensure_collection_is_idempotent(vector_store):
    vector_store.ensure_collection()  # second call on an existing collection
    schema = vector_store.client.get_collection(vector_store.collection).payload_schema
    assert {"doc_id", "run_id"} <= set(schema)


def test_ensure_collection_rejects_incompatible_dense_config(integration_services):
    from qdrant_client import QdrantClient

    from app.services.vector_store import VectorStore

    collection = f"test_docs_bad_{uuid.uuid4().hex[:12]}"
    client = QdrantClient(url=integration_services["qdrant_url"], timeout=5)
    client.create_collection(
        collection_name=collection,
        vectors_config={"dense": VectorParams(size=8, distance=Distance.COSINE)},
        sparse_vectors_config={
            "sparse": SparseVectorParams(
                index=SparseIndexParams(on_disk=False), modifier=Modifier.IDF
            )
        },
    )
    try:
        store = VectorStore(url=integration_services["qdrant_url"], collection=collection)
        with pytest.raises(IndexConfigChangedError, match="(?i)dense|dimension|768"):
            store.ensure_collection()
    finally:
        client.delete_collection(collection)
        client.close()
