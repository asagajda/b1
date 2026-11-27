"""Embedding vector contract tests with deterministic fake models.

Catches: wrong-count/wrong-dimension/NaN/infinite dense vectors reaching
Qdrant, misaligned sparse indices/values, and non-finite sparse weights.
The fake model is injected through the EmbeddingService seam — no torch,
no model downloads.
"""

import math

import pytest

from app.api.errors import EmbeddingOutputInvalidError
from app.config import settings
from app.services.search import EmbeddingService, _validate_sparse_query

DIM = settings.embedding_dim


class FakeEmbeddingModel:
    """Programmed stand-in for HuggingFaceEmbeddings."""

    def __init__(self, documents=None, query=None):
        self._documents = documents
        self._query = query

    def embed_documents(self, texts):
        return self._documents

    def embed_query(self, text):
        return self._query


def _dense(value=0.1):
    return [value] * DIM


def test_wrong_count_rejected():
    service = EmbeddingService(model=FakeEmbeddingModel(documents=[_dense()]))

    with pytest.raises(EmbeddingOutputInvalidError):
        service.embed_texts(["one", "two"])


def test_wrong_dimension_rejected():
    service = EmbeddingService(
        model=FakeEmbeddingModel(documents=[[0.1] * (DIM - 1)])
    )

    with pytest.raises(EmbeddingOutputInvalidError):
        service.embed_texts(["one"])


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_component_rejected(bad):
    vector = _dense()
    vector[17] = bad
    service = EmbeddingService(model=FakeEmbeddingModel(documents=[vector]))

    with pytest.raises(EmbeddingOutputInvalidError):
        service.embed_texts(["one"])


def test_valid_vectors_pass():
    service = EmbeddingService(
        model=FakeEmbeddingModel(documents=[_dense(0.1), _dense(0.2)])
    )

    vectors = service.embed_texts(["one", "two"])

    assert len(vectors) == 2
    assert len(vectors[0]) == DIM


def test_query_vector_validated():
    good = EmbeddingService(model=FakeEmbeddingModel(query=_dense()))
    assert good.embed_query("вопрос") == _dense()

    wrong_dim = EmbeddingService(model=FakeEmbeddingModel(query=[0.1] * 3))
    with pytest.raises(EmbeddingOutputInvalidError):
        wrong_dim.embed_query("вопрос")

    nan_query = _dense()
    nan_query[0] = math.nan
    bad = EmbeddingService(model=FakeEmbeddingModel(query=nan_query))
    with pytest.raises(EmbeddingOutputInvalidError):
        bad.embed_query("вопрос")


class _Sparse:
    def __init__(self, indices, values):
        self.indices = indices
        self.values = values


def test_sparse_query_mismatched_lengths_rejected():
    with pytest.raises(EmbeddingOutputInvalidError):
        _validate_sparse_query(_Sparse([1, 2], [0.5]))


def test_sparse_query_negative_index_rejected():
    with pytest.raises(EmbeddingOutputInvalidError):
        _validate_sparse_query(_Sparse([-1], [0.5]))


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_sparse_query_non_finite_value_rejected(bad):
    with pytest.raises(EmbeddingOutputInvalidError):
        _validate_sparse_query(_Sparse([1], [bad]))


def test_sparse_query_valid_passes():
    query = _Sparse([1, 2], [0.5, 0.7])
    _validate_sparse_query(query)  # must not raise
