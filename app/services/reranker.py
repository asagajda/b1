"""Cross-encoder reranker for re-ranking search candidates."""

import logging
from typing import Optional

from sentence_transformers import CrossEncoder

from app.config import settings

logger = logging.getLogger(__name__)


class Reranker:
    """
    Cross-encoder reranker.
    
    Scores (query, passage) pairs and returns top-K passages
    sorted by relevance score.
    """

    def __init__(self):
        self._model: Optional[CrossEncoder] = None

    @property
    def model(self) -> CrossEncoder:
        if self._model is None:
            logger.info(f"Loading reranker model: {settings.reranker_model}")
            self._model = CrossEncoder(
                settings.reranker_model,
                device=settings.device,
            )
            logger.info("Reranker model loaded")
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        top_k: Optional[int] = None,
    ) -> list[dict]:
        """
        Re-rank candidates by cross-encoder score.
        
        Each candidate dict must have a 'text' key.
        Returns a new list sorted by score descending, with '_rerank_score' added.
        """
        if not candidates:
            return []

        k = top_k or settings.reranker_output_k

        # Build pairs
        pairs = [(query, c["text"]) for c in candidates]

        # Score
        scores = self.model.predict(pairs)

        # Attach scores and sort
        scored = []
        for candidate, score in zip(candidates, scores):
            entry = {**candidate, "_rerank_score": float(score)}
            scored.append(entry)

        scored.sort(key=lambda x: x["_rerank_score"], reverse=True)
        result = scored[:k]

        logger.info(
            f"Reranked {len(candidates)} candidates → top {len(result)}, "
            f"best score={result[0]['_rerank_score']:.4f}" if result else "no results"
        )
        return result


# Singleton
reranker = Reranker()
