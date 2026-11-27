"""Sparse vector encoding via FastEmbed (Qdrant/bm25 by default).

Models like Qdrant/bm25 are stateless: token ids are stable hashes of
the (stemmed) token, so the same text yields the same sparse indices in
any process. There is no fitted vocabulary to keep in sync between the
indexing worker and the API process, and IDF is applied by Qdrant at
query time from live collection statistics (sparse `modifier=IDF`).

The backend is hidden behind the SparseEncoder protocol so the sparse
model can be swapped later (e.g. MiniCOIL via FastEmbed, or a custom
SPLADE backend) without touching indexing/search code.
"""

import logging
from typing import Protocol

from qdrant_client.models import SparseVector

from app.config import settings

logger = logging.getLogger(__name__)

# Sparse algorithm identity: bump when the produced sparse vectors change for
# identical input (tokenization, weighting, backend semantics). Part of the
# index fingerprint, so a bump requires reindexing.
SPARSE_ALGORITHM_VERSION = "fastembed-bm25-v1"


class SparseEncoder(Protocol):
    """Interface for sparse encoders (BM25, MiniCOIL, SPLADE, ...)."""

    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        """Encode document texts as sparse vectors (TF / learned weights)."""
        ...

    def embed_query(self, text: str) -> SparseVector:
        """Encode a query as a sparse vector."""
        ...


class FastEmbedSparseEncoder:
    """Sparse encoder backed by fastembed.SparseTextEmbedding."""

    def __init__(self, model=None):
        self._model = model

    @property
    def loaded(self) -> bool:
        """Readiness metadata: True once a usable instance exists (no load)."""
        return self._model is not None

    @property
    def model(self):
        if self._model is None:
            from fastembed import SparseTextEmbedding

            kwargs = {}
            if settings.sparse_model == "Qdrant/bm25":
                kwargs = {
                    "k": settings.bm25_k1,
                    "b": settings.bm25_b,
                    "language": settings.sparse_language,
                }
            logger.info(f"Loading sparse model: {settings.sparse_model}, kwargs={kwargs}")
            self._model = SparseTextEmbedding(model_name=settings.sparse_model, **kwargs)
            logger.info("Sparse model loaded")
        return self._model

    @staticmethod
    def _to_sparse_vector(embedding) -> SparseVector:
        return SparseVector(
            indices=[int(i) for i in embedding.indices],
            values=[float(v) for v in embedding.values],
        )

    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        return [self._to_sparse_vector(e) for e in self.model.embed(texts)]

    def embed_query(self, text: str) -> SparseVector:
        return self._to_sparse_vector(next(iter(self.model.query_embed(text))))


# Singleton
sparse_encoder = FastEmbedSparseEncoder()
