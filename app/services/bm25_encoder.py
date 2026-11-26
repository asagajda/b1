"""BM25 sparse vector encoder for hybrid search."""

import re
import math
import logging
from collections import Counter
from typing import Optional

logger = logging.getLogger(__name__)

# Regex for tokenization: supports Cyrillic, Latin, digits
TOKEN_RE = re.compile(r"[а-яА-ЯёЁa-zA-Z0-9]+")


class BM25Encoder:
    """
    BM25 sparse vector encoder.
    
    Fits on a corpus of documents and produces sparse vectors
    (indices, values) compatible with Qdrant's SparseVector format.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75, min_df: int = 2, max_df_frac: float = 0.9):
        self.k1 = k1
        self.b = b
        self.min_df = min_df
        self.max_df_frac = max_df_frac
        self.vocab: dict[str, int] = {}
        self.idf: dict[int, float] = {}
        self.avg_dl: float = 0.0
        self.n_docs: int = 0
        self._fitted = False

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return TOKEN_RE.findall(text.lower())

    def fit(self, documents: list[str]) -> None:
        """Build vocabulary and IDF from a list of document texts."""
        tokenized = [self.tokenize(doc) for doc in documents]
        self.n_docs = len(tokenized)
        if self.n_docs == 0:
            self._fitted = True
            return

        # Document frequency
        df: Counter = Counter()
        total_len = 0
        for tokens in tokenized:
            total_len += len(tokens)
            for token in set(tokens):
                df[token] += 1

        self.avg_dl = total_len / self.n_docs if self.n_docs > 0 else 1.0

        # Filter by document frequency
        max_df = int(self.max_df_frac * self.n_docs)
        filtered_terms = {
            term for term, freq in df.items()
            if self.min_df <= freq <= max_df
        }

        # Build vocabulary
        self.vocab = {}
        for term in sorted(filtered_terms):
            self.vocab[term] = len(self.vocab)

        # Compute IDF (BM25 variant)
        self.idf = {}
        for term, idx in self.vocab.items():
            freq = df[term]
            self.idf[idx] = math.log((self.n_docs - freq + 0.5) / (freq + 0.5) + 1.0)

        self._fitted = True
        logger.info(
            f"BM25 fitted: {self.n_docs} docs, vocab size={len(self.vocab)}, "
            f"avg_dl={self.avg_dl:.1f}"
        )

    def encode(self, text: str) -> tuple[list[int], list[float]]:
        """
        Encode text as a sparse BM25 vector.
        
        Returns (indices, values) for Qdrant SparseVector.
        """
        if not self._fitted:
            raise RuntimeError("BM25Encoder not fitted. Call fit() first.")

        tokens = self.tokenize(text)
        if not tokens:
            return [], []

        tf = Counter(tokens)
        dl = len(tokens)

        indices = []
        values = []

        for token, count in tf.items():
            if token not in self.vocab:
                continue
            idx = self.vocab[token]
            # BM25 term weight
            tf_norm = (count * (self.k1 + 1)) / (
                count + self.k1 * (1 - self.b + self.b * dl / max(self.avg_dl, 1.0))
            )
            weight = self.idf.get(idx, 0.0) * tf_norm
            if weight > 0:
                indices.append(idx)
                values.append(round(weight, 6))

        return indices, values

    def encode_batch(self, texts: list[str]) -> list[tuple[list[int], list[float]]]:
        """Encode a batch of texts."""
        return [self.encode(text) for text in texts]
