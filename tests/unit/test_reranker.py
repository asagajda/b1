"""Reranker contract tests with a deterministic fake cross-encoder.

Catches: duplicate candidate IDs reaching the model, missing/NaN/infinite
scores silently accepted, nondeterministic tie ordering, top-k slicing
drift, and a regression to top-level sentence_transformers imports (which
would break the fast test environment). No torch/model downloads.
"""

import math
import sys

import pytest

from app.api.errors import RerankerOutputInvalidError
from app.services.reranker import Reranker


def _candidate(chunk_index, text="текст фрагмента"):
    return {"chunk_index": chunk_index, "text": text}


class FakeCrossEncoder:
    """Programmed stand-in for sentence_transformers.CrossEncoder."""

    def __init__(self, scores=None):
        self._scores = scores
        self.calls = []

    def predict(self, pairs):
        self.calls.append(list(pairs))
        if isinstance(self._scores, Exception):
            raise self._scores
        return list(self._scores)


def _reranker(scores):
    return Reranker(model=FakeCrossEncoder(scores))


def test_duplicate_chunk_index_rejected_before_predict():
    model = FakeCrossEncoder([0.9, 0.8])
    reranker = Reranker(model=model)
    candidates = [_candidate(3), _candidate(3)]

    with pytest.raises(RerankerOutputInvalidError):
        reranker.rerank("вопрос", candidates)

    assert model.calls == [], "duplicates must be rejected before scoring"


def test_missing_text_or_chunk_index_rejected():
    model = FakeCrossEncoder([0.9])
    reranker = Reranker(model=model)

    with pytest.raises(RerankerOutputInvalidError):
        reranker.rerank("вопрос", [{"chunk_index": 1}])  # no text
    with pytest.raises(RerankerOutputInvalidError):
        reranker.rerank("вопрос", [{"text": "текст"}])  # no chunk_index

    assert model.calls == []


def test_score_count_mismatch_rejected():
    reranker = _reranker([0.9])  # two candidates, one score

    with pytest.raises(RerankerOutputInvalidError):
        reranker.rerank("вопрос", [_candidate(0), _candidate(1)])


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_nan_and_infinite_scores_rejected(bad):
    reranker = _reranker([0.9, bad])

    with pytest.raises(RerankerOutputInvalidError):
        reranker.rerank("вопрос", [_candidate(0), _candidate(1)])


def test_equal_scores_sort_by_ascending_chunk_index():
    # Fused order is not guaranteed for ties; the reranker must be deterministic.
    reranker = _reranker([0.5, 0.5, 0.9])
    candidates = [_candidate(7), _candidate(2), _candidate(9)]

    result = reranker.rerank("вопрос", candidates)

    assert [c["chunk_index"] for c in result] == [9, 2, 7]
    assert result[0]["_rerank_score"] == 0.9


def test_top_k_slice_deterministic():
    reranker = _reranker([0.5, 0.5, 0.9])
    candidates = [_candidate(7), _candidate(2), _candidate(9)]

    result = reranker.rerank("вопрос", candidates, top_k=2)

    assert [c["chunk_index"] for c in result] == [9, 2]


def test_empty_candidates_short_circuit():
    model = FakeCrossEncoder([0.9])
    reranker = Reranker(model=model)

    assert reranker.rerank("вопрос", []) == []
    assert model.calls == []


def test_original_candidates_not_mutated():
    reranker = _reranker([0.7])
    candidate = _candidate(0)

    result = reranker.rerank("вопрос", [candidate])

    assert "_rerank_score" not in candidate
    assert result[0]["_rerank_score"] == 0.7


def test_module_import_does_not_load_sentence_transformers():
    # The fast test env has no torch; a top-level import would break collection.
    assert "sentence_transformers" not in sys.modules


# === Initialization: double-checked under a lock, readiness metadata ===


def test_concurrent_first_use_creates_exactly_one_instance():
    import threading
    import time

    loads = []

    def slow_loader():
        loads.append(1)
        time.sleep(0.05)  # widen the race window
        return FakeCrossEncoder([-1.0])

    r = Reranker(loader=slow_loader)
    results = []
    threads = [threading.Thread(target=lambda: results.append(r.model)) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)

    assert len(loads) == 1  # at most one instance under concurrent first use
    assert len(results) == 8
    assert all(m is results[0] for m in results)


def test_loaded_flag_reflects_initialization_without_loading():
    calls = []

    def loader():
        calls.append(1)
        return FakeCrossEncoder([0.0])

    r = Reranker(loader=loader)
    assert r.loaded is False
    assert calls == []  # reading the flag never triggers a load
    r.model  # trigger the load
    assert r.loaded is True
    assert len(calls) == 1


def test_embedding_and_sparse_expose_loaded_flags():
    from app.services.search import EmbeddingService
    from app.services.sparse_encoder import FastEmbedSparseEncoder

    assert EmbeddingService(model=object()).loaded is True
    assert EmbeddingService().loaded is False
    assert FastEmbedSparseEncoder(model=object()).loaded is True
    assert FastEmbedSparseEncoder().loaded is False
