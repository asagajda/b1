"""Cross-encoder reranker for re-ranking search candidates.

Model outputs are untrusted: candidate identity is validated before scoring,
score count/finiteness after, and ordering is fully deterministic
(``(-score, chunk_index)``) so equal scores never depend on fused-input order.
The sentence_transformers import is lazy so this module stays importable in
the fast test environment (no torch).
"""

import logging
import math
import threading
from typing import Optional

from app.api.errors import RerankerOutputInvalidError
from app.config import settings

logger = logging.getLogger(__name__)


def _validate_candidates(candidates: list[dict]) -> None:
    """Reject malformed candidates BEFORE any model call.

    Candidate identity within one query is (doc_id, run_id, chunk_index); the
    first two are fixed per query, so a duplicate chunk_index means the
    retrieval layer returned the same chunk twice — scoring it would make the
    fused order nondeterministic and double-count evidence.
    """
    seen: set[int] = set()
    for position, candidate in enumerate(candidates):
        chunk_index = candidate.get("chunk_index")
        if not isinstance(chunk_index, int) or isinstance(chunk_index, bool):
            raise RerankerOutputInvalidError(
                f"Candidate at position {position} has no integer chunk_index"
            )
        if not isinstance(candidate.get("text"), str):
            raise RerankerOutputInvalidError(
                f"Candidate chunk_index={chunk_index} has no text"
            )
        if chunk_index in seen:
            raise RerankerOutputInvalidError(
                f"Duplicate candidate chunk_index={chunk_index}"
            )
        seen.add(chunk_index)


class Reranker:
    """
    Cross-encoder reranker.

    Scores (query, passage) pairs and returns top-K passages sorted by
    (-score, chunk_index). ``model`` is the test seam: any object with
    ``predict(pairs) -> sequence of floats``. ``loader`` is the lazy-init
    test seam. Initialization is double-checked under a lock: concurrent
    first requests create at most one instance.
    """

    def __init__(self, model=None, loader=None):
        self._model = model
        self._loader = loader
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        """Readiness metadata: True once a usable instance exists.

        Never triggers a load — readiness inspects, it does not initialize.
        """
        return self._model is not None

    @property
    def model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    self._model = self._load()
        return self._model

    def _load(self):
        if self._loader is not None:
            return self._loader()
        from sentence_transformers import CrossEncoder

        logger.info(f"Loading reranker model: {settings.reranker_model}")
        # The configured immutable revision reaches the runtime constructor;
        # an empty setting stays an explicitly unpinned tag (None).
        model = CrossEncoder(
            settings.reranker_model,
            device=settings.device,
            revision=settings.reranker_revision or None,
        )
        logger.info("Reranker model loaded")
        return model

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        top_k: Optional[int] = None,
    ) -> list[dict]:
        """
        Re-rank candidates by cross-encoder score.

        Each candidate dict must have 'text' (str) and 'chunk_index' (int).
        Returns a new list sorted by (-score, chunk_index), with
        '_rerank_score' added; inputs are not mutated. Invalid model output
        (missing/extra/NaN/infinite scores) raises RerankerOutputInvalidError.
        """
        if not candidates:
            return []

        _validate_candidates(candidates)
        k = top_k or settings.reranker_output_k

        pairs = [(query, c["text"]) for c in candidates]
        scores = list(self.model.predict(pairs))

        if len(scores) != len(candidates):
            raise RerankerOutputInvalidError(
                f"Reranker returned {len(scores)} scores for "
                f"{len(candidates)} candidates"
            )

        scored = []
        for candidate, raw_score in zip(candidates, scores):
            score = float(raw_score)
            if not math.isfinite(score):
                raise RerankerOutputInvalidError(
                    f"Reranker returned a non-finite score for "
                    f"chunk_index={candidate['chunk_index']}"
                )
            scored.append({**candidate, "_rerank_score": score})

        scored.sort(key=lambda e: (-e["_rerank_score"], e["chunk_index"]))
        result = scored[:k]

        logger.info(
            f"Reranked {len(candidates)} candidates → top {len(result)}, "
            f"best score={result[0]['_rerank_score']:.4f}" if result else "no results"
        )
        return result


# Singleton
reranker = Reranker()
