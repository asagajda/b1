"""Qdrant vector store operations: collection management, upsert, hybrid search."""

import uuid
import logging
from typing import Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    PointStruct,
    SparseVector,
    VectorParams,
    SparseVectorParams,
    SparseIndexParams,
    Distance,
    Filter,
    FieldCondition,
    MatchValue,
    PayloadSchemaType,
    Prefetch,
    ScrollRequest,
)
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from app.config import settings

logger = logging.getLogger(__name__)


class VectorStore:
    """Manages Qdrant collection and operations for document fragments."""

    def __init__(self):
        self.client = QdrantClient(url=settings.qdrant_url, timeout=60)
        self.collection = settings.qdrant_collection

    # ------------------------------------------------------------------
    # Collection management
    # ------------------------------------------------------------------

    def ensure_collection(self) -> None:
        """Create collection if it doesn't exist, with dense + sparse vectors."""
        collections = [c.name for c in self.client.get_collections().collections]
        if self.collection in collections:
            logger.info(f"Collection '{self.collection}' already exists")
            return

        logger.info(f"Creating collection '{self.collection}'")
        self.client.create_collection(
            collection_name=self.collection,
            vectors={
                "dense": VectorParams(
                    size=settings.embedding_dim,
                    distance=Distance.COSINE,
                )
            },
            sparse_vectors={
                "sparse": SparseVectorParams(
                    index=SparseIndexParams(on_disk=False)
                )
            },
        )
        # Create payload index on doc_id for fast filtering
        self.client.create_payload_index(
            collection_name=self.collection,
            field_name="doc_id",
            field_schema=PayloadSchemaType.KEYWORD,
        )
        logger.info(f"Collection '{self.collection}' created with payload index on doc_id")

    def delete_document(self, doc_id: str) -> None:
        """Delete all points belonging to a document."""
        self.client.delete(
            collection_name=self.collection,
            points_selector=Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
            ),
        )
        logger.info(f"Deleted all points for doc_id={doc_id}")

    # ------------------------------------------------------------------
    # Upsert
    # ------------------------------------------------------------------

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((ConnectionError, TimeoutError, Exception)),
        reraise=True,
    )
    def upsert_chunks(
        self,
        chunks: list[dict],
        dense_vectors: list[list[float]],
        sparse_vectors: list[tuple[list[int], list[float]]],
    ) -> None:
        """
        Insert or update chunk points in Qdrant.
        
        Each chunk dict must have: doc_id, doc_title, chunk_index,
        page_from, page_to, section, text, char_start, char_end.
        """
        points = []
        for i, (chunk, dense, (sp_indices, sp_values)) in enumerate(
            zip(chunks, dense_vectors, sparse_vectors)
        ):
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{chunk['doc_id']}:{chunk['chunk_index']}"))
            points.append(
                PointStruct(
                    id=point_id,
                    vector={
                        "dense": dense,
                        "sparse": SparseVector(indices=sp_indices, values=sp_values),
                    },
                    payload={
                        "doc_id": chunk["doc_id"],
                        "doc_title": chunk["doc_title"],
                        "chunk_index": chunk["chunk_index"],
                        "page_from": chunk["page_from"],
                        "page_to": chunk["page_to"],
                        "section": chunk["section"],
                        "text": chunk["text"],
                        "char_start": chunk["char_start"],
                        "char_end": chunk["char_end"],
                    },
                )
            )

        # Upsert in batches to avoid memory issues
        batch_size = 100
        for start in range(0, len(points), batch_size):
            batch = points[start : start + batch_size]
            self.client.upsert(collection_name=self.collection, points=batch)

        logger.info(f"Upserted {len(points)} points for collection '{self.collection}'")

    # ------------------------------------------------------------------
    # Hybrid search
    # ------------------------------------------------------------------

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((ConnectionError, TimeoutError, Exception)),
        reraise=True,
    )
    def hybrid_search(
        self,
        doc_id: str,
        dense_query: list[float],
        sparse_query: SparseVector,
        limit: Optional[int] = None,
    ) -> tuple[list[dict], int, int]:
        """
        Perform hybrid search (dense + sparse with RRF fusion) for a document.
        
        Returns:
            - list of payload dicts (candidates after fusion)
            - dense_limit used
            - sparse_limit used
        """
        doc_filter = Filter(
            must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
        )

        dense_limit = settings.dense_search_limit
        sparse_limit = settings.sparse_search_limit
        fused_limit = limit or settings.reranker_top_k

        result = self.client.query_points(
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
        return candidates, dense_limit, sparse_limit

    # ------------------------------------------------------------------
    # Document listing
    # ------------------------------------------------------------------

    def get_document_ids(self) -> list[str]:
        """Scroll through the collection and return unique doc_ids."""
        doc_ids = set()
        offset = None
        while True:
            result = self.client.scroll(
                collection_name=self.collection,
                limit=100,
                offset=offset,
                with_payload=["doc_id"],
                with_vectors=False,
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
