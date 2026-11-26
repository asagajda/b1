"""Search pipeline: orchestrate embedding, hybrid search, reranking, and LLM."""

import logging
from typing import Optional

from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client.models import SparseVector

from app.config import settings
from app.services.vector_store import vector_store
from app.services.bm25_encoder import BM25Encoder
from app.services.reranker import reranker
from app.services.llm_service import llm_service, parse_answer
from app.models.schemas import AnswerResponse, Citation, SearchDebug

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Dense embedding service using LangChain + HuggingFace."""

    def __init__(self):
        self._model: Optional[HuggingFaceEmbeddings] = None

    @property
    def model(self) -> HuggingFaceEmbeddings:
        if self._model is None:
            logger.info(f"Loading embedding model: {settings.embedding_model}")
            device = settings.device if settings.device != "cpu" else "cpu"
            self._model = HuggingFaceEmbeddings(
                model_name=settings.embedding_model,
                model_kwargs={"device": device},
                encode_kwargs={"normalize_embeddings": True},
            )
            logger.info("Embedding model loaded")
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return self.model.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.model.embed_query(text)


# Singletons
embedding_service = EmbeddingService()

# BM25 encoder is per-indexing-job (fitted on each document's chunks)
# For query-time, we need a global BM25 fitted on all chunks.
# Since all chunks are in Qdrant, we'll maintain a BM25 index in memory
# that gets rebuilt when documents are indexed.
_global_bm25: Optional[BM25Encoder] = None


def get_global_bm25() -> Optional[BM25Encoder]:
    return _global_bm25


def set_global_bm25(encoder: BM25Encoder) -> None:
    global _global_bm25
    _global_bm25 = encoder


def build_bm25_from_chunks(chunks: list[dict]) -> BM25Encoder:
    """Build a BM25 encoder from chunk texts."""
    encoder = BM25Encoder(k1=settings.bm25_k1, b=settings.bm25_b)
    texts = [c["text"] for c in chunks]
    encoder.fit(texts)
    return encoder


def query_bm25(encoder: BM25Encoder, query: str) -> SparseVector:
    """Encode a query as a sparse BM25 vector."""
    indices, values = encoder.encode(query)
    return SparseVector(indices=indices, values=values)


async def answer_question(
    doc_id: str,
    question: str,
    include_debug: bool = False,
) -> AnswerResponse:
    """
    Full search pipeline:
    1. Encode query (dense + sparse)
    2. Hybrid search in Qdrant
    3. Rerank candidates
    4. Generate answer with LLM
    5. Format response with citations
    """
    bm25 = get_global_bm25()
    if bm25 is None:
        return AnswerResponse(
            answer="Сервис не готов: индекс ещё не построен. Загрузите документ и дождитесь завершения индексации.",
            found=False,
            citations=[],
        )

    # 1. Encode query
    dense_query = embedding_service.embed_query(question)
    sparse_query = query_bm25(bm25, question)

    # 2. Hybrid search
    candidates, dense_limit, sparse_limit = vector_store.hybrid_search(
        doc_id=doc_id,
        dense_query=dense_query,
        sparse_query=sparse_query,
    )

    if not candidates:
        return AnswerResponse(
            answer="В документе нет сведений, необходимых для ответа на вопрос.",
            found=False,
            citations=[],
            debug=SearchDebug(
                dense_candidates=dense_limit,
                sparse_candidates=sparse_limit,
                fused_candidates=0,
                reranked_candidates=0,
                used_chunk_indices=[],
            ) if include_debug else None,
        )

    # 3. Rerank
    reranked = reranker.rerank(question, candidates)

    # 4. LLM answer
    raw_answer = llm_service.answer(question, reranked)
    found, clean_answer = parse_answer(raw_answer)

    # 5. Build citations from reranked chunks used as context
    citations = []
    used_indices = []
    for i, chunk in enumerate(reranked):
        citations.append(Citation(
            text=chunk.get("text", ""),
            page=chunk.get("page_from", 0),
            page_to=chunk.get("page_to"),
            section=chunk.get("section", ""),
            chunk_index=chunk.get("chunk_index", 0),
            score=chunk.get("_rerank_score"),
        ))
        used_indices.append(i)

    debug = None
    if include_debug:
        debug = SearchDebug(
            dense_candidates=dense_limit,
            sparse_candidates=sparse_limit,
            fused_candidates=len(candidates),
            reranked_candidates=len(reranked),
            used_chunk_indices=used_indices,
        )

    return AnswerResponse(
        answer=clean_answer,
        found=found,
        citations=citations,
        debug=debug,
    )
