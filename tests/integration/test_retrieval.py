"""Retrieval path integration tests against real Qdrant, deterministic vectors.

Hand-built orthonormal dense vectors and tag-sparse vectors make branch
behavior fully deterministic (no model downloads). A spy wraps
QdrantClient.query_points to prove the fusion contract: exactly one primary
fused query with dense+sparse prefetch and run-scoped filters; branch probes
only on debug requests, with identical filters, reporting actual IDs.

Catches: a second primary query sneaking in, debug probes altering or
replacing the fused query, filters drifting between primary and probes,
cross-document or cross-run leakage, fabricated branch counts, invalid
vectors reaching Qdrant (partial upserts), and diagnostics fields not
derived from real operations. Call-shape and isolation tests characterize
existing behavior (expected to pass immediately); branch-ID/validation
tests are RED until vector_store implements them.
"""

import pytest
from qdrant_client.models import FusionQuery, SparseVector

from app.api.errors import EmbeddingOutputInvalidError
from app.config import settings
from app.models.schemas import AnswerDraft, ClaimDraft
from app.services.search import answer_question
from app.services.vector_store import _resolve_fusion

pytestmark = pytest.mark.integration

DIM = settings.embedding_dim
FP = "fp-integration-test"


def _dense(seed: int) -> list[float]:
    vec = [0.0] * DIM
    vec[seed % DIM] = 1.0
    return vec


def _normalized_mix(seed_a: int, seed_b: int, weight: float) -> list[float]:
    vec = [0.0] * DIM
    vec[seed_a % DIM] = 1.0
    vec[seed_b % DIM] = weight
    norm = (1.0 + weight**2) ** 0.5
    return [v / norm for v in vec]


def _sparse(tag: int) -> SparseVector:
    return SparseVector(indices=[10_000 + tag], values=[1.0])


def _chunk(doc_id: str, idx: int, text: str, ocr_used: bool = False) -> dict:
    return {
        "doc_id": doc_id,
        "doc_title": "Test Doc",
        "chunk_index": idx,
        "page_from": 1,
        "page_to": 1,
        "section": "Оплата",
        "text": text,
        "char_start": idx * 100,
        "char_end": idx * 100 + len(text),
        "ocr_used": ocr_used,
    }


def _upsert(store, doc_id: str, run_id: str, specs: list[tuple]) -> None:
    """specs: (text, seed[, ocr_used]); chunk i gets dense e_seed, sparse tag seed."""
    chunks = [
        _chunk(doc_id, i, spec[0], ocr_used=spec[2] if len(spec) > 2 else False)
        for i, spec in enumerate(specs)
    ]
    store.upsert_run_chunks(
        doc_id=doc_id,
        run_id=run_id,
        chunks=chunks,
        dense_vectors=[_dense(spec[1]) for spec in specs],
        sparse_vectors=[_sparse(spec[1]) for spec in specs],
        source_sha256="0" * 64,
        index_fingerprint=FP,
    )


def _spy_on_query_points(store, monkeypatch):
    calls = []
    original = store.client.query_points

    def spy(**kwargs):
        calls.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(store.client, "query_points", spy)
    return calls


def _filter_pairs(flt) -> set[tuple[str, str]]:
    return {(cond.key, cond.match.value) for cond in flt.must}


# === Fusion call shape (characterization) ===


def test_single_primary_fused_query_with_run_scoped_prefetch(
    vector_store, monkeypatch
):
    _upsert(vector_store, "doc-a", "run-a", [("Пункт 4.2. Срок — 30 дней.", 0)])
    calls = _spy_on_query_points(vector_store, monkeypatch)

    vector_store.hybrid_search("doc-a", "run-a", _dense(0), _sparse(0))

    assert len(calls) == 1, "exactly one primary query_points call"
    (call,) = calls
    prefetch = call["prefetch"]
    assert len(prefetch) == 2
    dense_pre, sparse_pre = prefetch
    assert dense_pre.using == "dense"
    assert dense_pre.limit == settings.dense_search_limit
    assert sparse_pre.using == "sparse"
    assert sparse_pre.limit == settings.sparse_search_limit
    expected = {("doc_id", "doc-a"), ("run_id", "run-a")}
    assert _filter_pairs(dense_pre.filter) == expected
    assert _filter_pairs(sparse_pre.filter) == expected
    assert isinstance(call["query"], FusionQuery)
    assert call["query"].fusion == _resolve_fusion(settings.fusion_method)
    assert call["limit"] == settings.reranker_top_k
    assert call["with_payload"] is True


# === Orchestration through the real store ===


class _FakeRanker:
    def rerank(self, query, candidates, top_k=None):
        return list(candidates)


class _FakeLLM:
    def __init__(self, draft):
        self._draft = draft
        self.calls = []

    def generate_draft(self, question, chunks, *, deadline=None):
        self.calls.append(list(chunks))
        return self._draft

    def verify_claims(self, question, claims, *, deadline=None):
        from app.models.schemas import (
            ClaimVerdict,
            ClaimVerification,
            VerificationResult,
        )

        return VerificationResult(
            claims=[
                ClaimVerification(claim_id=c["claim_id"], verdict=ClaimVerdict.SUPPORTED)
                for c in claims
            ],
            covers_all_claims=True,
        )

    def check_answerability(self, question, chunks, *, deadline=None):
        return False

    def repair_draft(self, question, chunks, feedback, *, deadline=None):
        return self._draft


class _FakeEmbedder:
    def __init__(self, vector):
        self._vector = vector

    def embed_query(self, text):
        return self._vector


class _FakeSparse:
    def __init__(self, vector):
        self._vector = vector

    def embed_query(self, text):
        return self._vector


def _ask(store, *, dense, sparse, draft, include_debug):
    llm = _FakeLLM(draft)
    response = answer_question(
        doc_id="doc-a",
        run_id="run-a",
        question="Какой срок оплаты?",
        include_debug=include_debug,
        store=store,
        sparse=_FakeSparse(sparse),
        ranker=_FakeRanker(),
        llm=llm,
        embedder=_FakeEmbedder(dense),
    )
    return response, llm


def test_no_branch_probes_without_debug(vector_store, monkeypatch):
    _upsert(vector_store, "doc-a", "run-a", [("Пункт 4.2. Срок — 30 дней.", 0)])
    calls = _spy_on_query_points(vector_store, monkeypatch)
    draft = AnswerDraft(
        found=True,
        claims=[ClaimDraft(text="Срок — 30 дней.", evidence_ids=[1])],
    )

    response, _ = _ask(
        vector_store, dense=_dense(0), sparse=_sparse(0), draft=draft,
        include_debug=False,
    )

    assert response.found is True
    assert response.debug is None
    assert len(calls) == 1, "debug=false must not trigger branch probes"


def test_debug_probes_use_identical_filters_and_report_actual_ids(
    vector_store, monkeypatch
):
    _upsert(
        vector_store,
        "doc-a",
        "run-a",
        [
            ("Пункт 4.2. Срок оплаты — 30 дней.", 0),
            ("Пункт 5.1. Адрес поставки — склад 7.", 1),
        ],
    )
    calls = _spy_on_query_points(vector_store, monkeypatch)
    draft = AnswerDraft(
        found=True,
        claims=[ClaimDraft(text="Срок оплаты — 30 дней.", evidence_ids=[1])],
    )

    response, llm = _ask(
        vector_store, dense=_dense(0), sparse=_sparse(0), draft=draft,
        include_debug=True,
    )

    # One primary fused query + exactly two debug probes.
    assert len(calls) == 3
    fused, probe_a, probe_b = calls
    assert "prefetch" in fused
    assert {probe_a["using"], probe_b["using"]} == {"dense", "sparse"}
    for probe in (probe_a, probe_b):
        assert probe["query_filter"] == fused["prefetch"][0].filter
        assert probe["with_payload"] == ["chunk_index"]
        assert probe["with_vectors"] is False

    debug = response.debug
    # Filtered branches return every filtered candidate with no score floor
    # (verified on Qdrant 1.12.1): counts include zero-score candidates and
    # the top scores carry the relevance signal.
    assert debug.dense_hits == 2
    assert debug.sparse_hits == 2
    assert debug.dense_chunk_ids == [0, 1]
    assert debug.sparse_chunk_ids == [0, 1]  # chunk 0 first: only it matches lexically
    assert debug.dense_top_score == 1.0
    assert debug.sparse_top_score > 0.0
    # Context/cited IDs derive from the actual pipeline, cited ⊆ context.
    assert debug.context_chunk_ids == [0, 1]
    assert debug.cited_chunk_ids == [0]
    assert debug.omitted_chunk_ids == []
    assert debug.fused_candidates == 2
    assert debug.reranked_candidates == 2
    # Stage timings from a monotonic clock; every stage that ran.
    assert set(debug.timings_ms) == {
        "embed", "search", "rerank", "select", "llm", "verify", "assemble", "total",
    }
    assert all(ms >= 0 for ms in debug.timings_ms.values())
    # Model identities and the stored index fingerprint.
    assert debug.models == {
        "embedding": settings.embedding_model,
        "sparse": settings.sparse_model,
        "reranker": settings.reranker_model,
        "llm": settings.llm_model,
    }
    assert debug.index_fingerprint == FP
    # The model saw both fragments (both fit the budget).
    (seen,) = llm.calls
    assert [c["chunk_index"] for c in seen] == [0, 1]


# === Isolation (characterization) ===


def test_isolation_same_clause_two_documents(vector_store):
    _upsert(vector_store, "doc-a", "run-a", [("Пункт 4.2. Срок оплаты — 30 дней.", 0)])
    _upsert(
        vector_store, "doc-b", "run-b",
        [("Пункт 4.2. Срок оплаты — 45 дней.", 1, True)],  # OCR-provenanced chunk
    )

    for doc_id, run_id, seed, expected_text, expected_ocr in [
        ("doc-a", "run-a", 0, "Пункт 4.2. Срок оплаты — 30 дней.", False),
        ("doc-b", "run-b", 1, "Пункт 4.2. Срок оплаты — 45 дней.", True),
    ]:
        results = vector_store.hybrid_search(
            doc_id, run_id, _dense(seed), _sparse(seed)
        )
        assert len(results) == 1
        assert results[0]["doc_id"] == doc_id
        assert results[0]["run_id"] == run_id
        assert results[0]["text"] == expected_text
        # Per-chunk OCR provenance round-trips through the stored payload.
        assert results[0]["ocr_used"] is expected_ocr


def test_unaccepted_run_never_returned(vector_store):
    _upsert(vector_store, "doc-a", "run-old", [("Пункт 4.2. Срок — 30 дней.", 0)])
    _upsert(vector_store, "doc-a", "run-new", [("Пункт 4.2. Срок — 45 дней.", 0)])

    results = vector_store.hybrid_search("doc-a", "run-new", _dense(0), _sparse(0))

    assert len(results) == 1
    assert results[0]["run_id"] == "run-new"
    assert results[0]["text"] == "Пункт 4.2. Срок — 45 дней."


def test_paraphrase_dense_branch_still_retrieves(vector_store):
    _upsert(vector_store, "doc-a", "run-a", [("Пункт 4.2. Срок оплаты — 30 дней.", 0)])
    # Lexical mismatch simulated: sparse query term absent from the corpus.
    absent_sparse = SparseVector(indices=[999_999], values=[1.0])
    paraphrase_dense = _normalized_mix(0, 5, 0.01)

    results = vector_store.hybrid_search(
        "doc-a", "run-a", paraphrase_dense, absent_sparse
    )

    assert [r["chunk_index"] for r in results] == [0], (
        "dense branch must retrieve despite zero lexical overlap"
    )
    diag = vector_store.branch_diagnostics(
        "doc-a", "run-a", paraphrase_dense, absent_sparse
    )
    # Filtered branches return every filtered candidate with no score floor
    # (verified on Qdrant 1.12.1), so lexical support is read from the
    # scores: sparse found none, dense matched almost perfectly.
    assert diag["sparse_top_score"] == 0.0
    assert diag["dense_top_score"] > 0.99


# === Input validation at the storage boundary ===


def test_upsert_validation_fails_before_any_write(vector_store):
    chunk = _chunk("doc-a", 0, "текст")

    with pytest.raises(EmbeddingOutputInvalidError):
        vector_store.upsert_run_chunks(
            doc_id="doc-a",
            run_id="run-a",
            chunks=[chunk],
            dense_vectors=[_dense(0), _dense(1)],  # count mismatch
            sparse_vectors=[_sparse(0)],
            source_sha256="0" * 64,
            index_fingerprint=FP,
        )

    nan_vector = [0.0] * DIM
    nan_vector[3] = float("nan")
    with pytest.raises(EmbeddingOutputInvalidError):
        vector_store.upsert_run_chunks(
            doc_id="doc-a",
            run_id="run-a",
            chunks=[chunk],
            dense_vectors=[nan_vector],
            sparse_vectors=[_sparse(0)],
            source_sha256="0" * 64,
            index_fingerprint=FP,
        )

    with pytest.raises(EmbeddingOutputInvalidError):
        vector_store.upsert_run_chunks(
            doc_id="doc-a",
            run_id="run-a",
            chunks=[chunk],
            dense_vectors=[_dense(0)],
            sparse_vectors=[SparseVector(indices=[1, 2], values=[1.0])],
            source_sha256="0" * 64,
            index_fingerprint=FP,
        )

    assert vector_store.count_run_points(doc_id="doc-a", run_id="run-a") == 0, (
        "validation must fail before any point is written"
    )


def test_search_validation_fails_before_any_query(vector_store, monkeypatch):
    calls = _spy_on_query_points(vector_store, monkeypatch)

    with pytest.raises(EmbeddingOutputInvalidError):
        vector_store.hybrid_search("doc-a", "run-a", [0.1] * 3, _sparse(0))
    with pytest.raises(EmbeddingOutputInvalidError):
        vector_store.hybrid_search(
            "doc-a", "run-a", _dense(0),
            SparseVector(indices=[1], values=[float("inf")]),
        )

    assert calls == [], "invalid query vectors must fail before Qdrant is called"
