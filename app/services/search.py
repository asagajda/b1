"""Search pipeline: orchestrate embedding, hybrid search, reranking, and LLM.

The module stays importable without the heavy runtime stack (torch, qdrant,
fastembed, langchain_ollama): production singletons resolve lazily, and every
collaborator of ``answer_question`` is injectable for deterministic tests.
"""

import logging
import math
import time

from app.api.errors import (
    EmbeddingOutputInvalidError,
    EvidenceRejectedError,
    QuestionTooLongError,
)
from app.models.schemas import (
    NOT_FOUND_ANSWER,
    AnswerResponse,
    SearchDebug,
)
from app.services.claim_verifier import (
    ClaimSupportRejected,
    build_verification_input,
    ensure_supported,
    validate_verification,
)
from app.services.evidence import assemble_answer
from app.services.llm_service import SYSTEM_PROMPT, llm_service
from app.services.reliability import Deadline

logger = logging.getLogger(__name__)

# Conservative token estimate where no provider tokenizer is available:
# qwen2.5 BPE averages ~3-4 chars/token on Russian prose, so 2 chars/token
# overestimates usage and the selector under-fills the window (safe
# direction). len() counts code points; astral characters count extra —
# again the safe direction.
CHARS_PER_TOKEN = 2
# Chat-template framing per message (system + human), a documented constant.
MESSAGE_OVERHEAD_TOKENS = 32
# Literal wrapper of the human message around context and question; must
# match llm_service.generate_draft's f-string ("Фрагменты документа:\n" ...
# "\nВопрос: "). Priced once here; the drift-guard test pins the header half.
_HUMAN_WRAPPER = "Фрагменты документа:\n\nВопрос: "


def estimate_tokens(text: str) -> int:
    """Documented conservative estimate: ceil(chars / CHARS_PER_TOKEN)."""
    return (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN


def _chunk_header(position: int, chunk: dict) -> str:
    """The exact header line llm_service._build_context emits for a fragment.

    Must stay byte-identical to the adapter format; the drift-guard test in
    tests/unit/test_context_budget.py compares against a real adapter message.
    """
    location = f"стр. {chunk.get('page_from', '?')}"
    if chunk.get("section"):
        location += f", раздел: {chunk['section']}"
    return f"[{position}] ({location})"


def _chunk_cost(position: int, chunk: dict) -> int:
    """Estimated prompt cost of one fragment, framing included.

    ``position`` is the fragment's 1-based place in the ORIGINAL reranked
    list, which is >= its position in the selected subset, so the digit
    width of "[N]" can only be overestimated — the safe direction.
    """
    framed = f"{_chunk_header(position, chunk)}\n{chunk.get('text', '')}\n\n"
    return estimate_tokens(framed)


def select_context(
    chunks: list[dict],
    question: str,
    *,
    num_ctx: int | None = None,
    max_tokens: int | None = None,
    safety_tokens: int | None = None,
) -> tuple[list[dict], list[int]]:
    """Select whole post-rerank chunks within the model's input budget.

    Budget: num_ctx - max_tokens - safety reserve - system prompt - message
    framing - question. Chunks are scanned in reranked order; a chunk that
    would exceed the remaining budget is omitted (its chunk_index recorded),
    never truncated, and scanning continues so a later smaller chunk can
    still fit. Raises QuestionTooLongError (422) when the question leaves no
    room for even the smallest candidate — which also guarantees a nonempty
    selection whenever candidates exist.
    """
    if num_ctx is None or max_tokens is None or safety_tokens is None:
        from app.config import settings

        num_ctx = settings.llm_num_ctx if num_ctx is None else num_ctx
        max_tokens = settings.llm_max_tokens if max_tokens is None else max_tokens
        safety_tokens = (
            settings.context_safety_tokens if safety_tokens is None else safety_tokens
        )

    input_budget = num_ctx - max_tokens - safety_tokens
    fixed = (
        estimate_tokens(SYSTEM_PROMPT)
        + 2 * MESSAGE_OVERHEAD_TOKENS
        + estimate_tokens(_HUMAN_WRAPPER)
    )
    remaining = input_budget - fixed - estimate_tokens(question)

    costs = [_chunk_cost(i + 1, chunk) for i, chunk in enumerate(chunks)]
    if costs and remaining < min(costs):
        raise QuestionTooLongError()

    selected: list[dict] = []
    omitted: list[int] = []
    for chunk, cost in zip(chunks, costs):
        if cost <= remaining:
            selected.append(chunk)
            remaining -= cost
        else:
            omitted.append(chunk["chunk_index"])
    return selected, omitted


def _validate_dense_vectors(vectors: list[list[float]], expected_count: int) -> None:
    """Reject malformed dense embeddings before they reach Qdrant or the LLM.

    Count, dimension, and finiteness are checked; contents are never logged.
    """
    if len(vectors) != expected_count:
        raise EmbeddingOutputInvalidError(
            f"Embedding model returned {len(vectors)} vectors "
            f"for {expected_count} texts"
        )
    from app.config import settings

    for position, vector in enumerate(vectors):
        if len(vector) != settings.embedding_dim:
            raise EmbeddingOutputInvalidError(
                f"Embedding vector {position} has dimension {len(vector)}, "
                f"expected {settings.embedding_dim}"
            )
        if not all(math.isfinite(component) for component in vector):
            raise EmbeddingOutputInvalidError(
                f"Embedding vector {position} contains non-finite components"
            )


def _validate_sparse_query(query) -> None:
    """Reject malformed sparse query vectors (alignment, index, finiteness)."""
    indices = list(query.indices)
    values = list(query.values)
    if len(indices) != len(values):
        raise EmbeddingOutputInvalidError(
            f"Sparse query has {len(indices)} indices but {len(values)} values"
        )
    if any(not isinstance(i, int) or i < 0 for i in indices):
        raise EmbeddingOutputInvalidError("Sparse query has a negative index")
    if not all(math.isfinite(v) for v in values):
        raise EmbeddingOutputInvalidError(
            "Sparse query contains non-finite values"
        )


class EmbeddingService:
    """Dense embedding service using LangChain + HuggingFace.

    ``model`` is the test seam: any object with embed_documents/embed_query.
    """

    def __init__(self, model=None):
        self._model = model

    @property
    def loaded(self) -> bool:
        """Readiness metadata: True once a usable instance exists (no load)."""
        return self._model is not None

    @property
    def model(self):
        if self._model is None:
            from langchain_huggingface import HuggingFaceEmbeddings

            from app.config import settings

            logger.info(f"Loading embedding model: {settings.embedding_model}")
            # The configured immutable revision reaches the runtime constructor
            # (model_kwargs pass through to SentenceTransformer); an empty
            # setting stays an explicitly unpinned tag (None), never a
            # silently different snapshot than preparation resolved.
            self._model = HuggingFaceEmbeddings(
                model_name=settings.embedding_model,
                model_kwargs={
                    "device": settings.device,
                    "revision": settings.embedding_revision or None,
                },
                encode_kwargs={"normalize_embeddings": True},
            )
            logger.info("Embedding model loaded")
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.embed_documents(texts)
        _validate_dense_vectors(vectors, expected_count=len(texts))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        vector = self.model.embed_query(text)
        _validate_dense_vectors([vector], expected_count=1)
        return vector


# Singletons
embedding_service = EmbeddingService()


def _default_store():
    from app.services.vector_store import vector_store

    return vector_store


def _default_sparse():
    from app.services.sparse_encoder import sparse_encoder

    return sparse_encoder


def _default_ranker():
    from app.services.reranker import reranker

    return reranker


def _elapsed_ms(start: float) -> float:
    return round((time.monotonic() - start) * 1000, 3)


def _model_identities() -> dict[str, str]:
    from app.config import settings

    return {
        "embedding": settings.embedding_model,
        "sparse": settings.sparse_model,
        "reranker": settings.reranker_model,
        "llm": settings.llm_model,
    }


def _build_debug(
    *,
    store,
    doc_id: str,
    run_id: str,
    dense_query,
    sparse_query,
    fused_candidates: int,
    reranked_candidates: int,
    context_ids: list[int],
    cited_ids: list[int],
    omitted_ids: list[int],
    reason: str | None,
    timings: dict[str, float],
    models: dict[str, str],
    fingerprint: str | None,
    verification_calls: int = 0,
) -> SearchDebug:
    """Assemble diagnostics from actual operations only.

    Branch counts/IDs come from the debug-only probes (never derived from
    fused results); timings come from the monotonic-clock stages that ran.
    """
    diag = store.branch_diagnostics(doc_id, run_id, dense_query, sparse_query)
    return SearchDebug(
        dense_hits=diag["dense_hits"],
        sparse_hits=diag["sparse_hits"],
        overlap=diag["overlap"],
        dense_top_score=diag["dense_top_score"],
        sparse_top_score=diag["sparse_top_score"],
        dense_chunk_ids=diag["dense_chunk_ids"],
        sparse_chunk_ids=diag["sparse_chunk_ids"],
        fused_candidates=fused_candidates,
        reranked_candidates=reranked_candidates,
        context_chunk_ids=context_ids,
        cited_chunk_ids=cited_ids,
        omitted_chunk_ids=omitted_ids,
        reason=reason,
        timings_ms=timings,
        verification_calls=verification_calls,
        models=models,
        index_fingerprint=fingerprint,
    )


def _not_found_response(
    reason: str,
    *,
    include_debug: bool,
    store,
    doc_id: str,
    run_id: str,
    dense_query,
    sparse_query,
    fused_candidates: int,
    reranked_candidates: int,
    context_ids: list[int],
    omitted_ids: list[int],
    timings: dict[str, float],
    models: dict[str, str],
    fingerprint: str | None,
    verification_calls: int = 0,
) -> AnswerResponse:
    debug = None
    if include_debug:
        debug = _build_debug(
            store=store,
            doc_id=doc_id,
            run_id=run_id,
            dense_query=dense_query,
            sparse_query=sparse_query,
            fused_candidates=fused_candidates,
            reranked_candidates=reranked_candidates,
            context_ids=context_ids,
            cited_ids=[],
            omitted_ids=omitted_ids,
            reason=reason,
            timings=timings,
            models=models,
            fingerprint=fingerprint,
            verification_calls=verification_calls,
        )
    return AnswerResponse(
        answer=NOT_FOUND_ANSWER,
        found=False,
        citations=[],
        debug=debug,
    )


def _verify_with_bounded_repair(
    *,
    llm,
    question: str,
    selected: list[dict],
    draft,
    doc_id: str,
    deadline: Deadline,
    repairs_used: int,
    verification_calls: int,
):
    """Semantic verification with at most one bounded repair (shared budget).

    Returns the supported draft. Raises EvidenceRejectedError when support
    still fails after the repair budget — a technical grounding error, never
    a silent found=false. Malformed verification fails closed inside
    validate_verification (LLMOutputInvalidError); verifier unavailability
    propagates as 503/504 from the reliability wrapper.
    """
    from app.config import settings

    while True:
        claims_input = build_verification_input(draft, selected, doc_id=doc_id)
        verification = llm.verify_claims(question, claims_input, deadline=deadline)
        verification_calls += 1
        validate_verification(
            verification,
            expected_claim_ids={claim["claim_id"] for claim in claims_input},
        )
        try:
            ensure_supported(verification)
            return draft, repairs_used, verification_calls
        except ClaimSupportRejected as rejection:
            if repairs_used >= settings.grounding_max_repairs:
                raise EvidenceRejectedError() from rejection
            repairs_used += 1
            logger.info(
                "Claim verification rejected %d claim(s); one bounded repair",
                len(rejection.unsupported),
            )
            draft = llm.repair_draft(
                question, selected, rejection.feedback(), deadline=deadline
            )
            if not draft.found:
                raise EvidenceRejectedError() from rejection


def answer_question(
    doc_id: str,
    run_id: str,
    question: str,
    include_debug: bool = False,
    *,
    store=None,
    sparse=None,
    ranker=None,
    llm=None,
    embedder=None,
) -> AnswerResponse:
    """
    Full search pipeline (blocking; called from a synchronous route handler):
    1. Encode query (dense + sparse, both contract-validated)
    2. Hybrid search in Qdrant, restricted to the document's accepted run
    3. Rerank candidates (validated, deterministic order)
    4. Select whole chunks within the context budget
    5. Generate a structured draft with the LLM (one call)
    6. Verify claim support semantically (one bounded verification call, at
       most one repair), after a bounded answerability check for refusals
    7. Authorize evidence and assemble server-side citations

    Genuine not-found outcomes (no candidates, verifier-confirmed model
    refusal) return the fixed not-found answer; malformed model output,
    rejected evidence, unsupported claims after the repair budget, over-budget
    questions, and provider failures propagate as technical errors — never
    found=false. One deadline bounds generation, verification, and repair.
    """
    store = store if store is not None else _default_store()
    sparse = sparse if sparse is not None else _default_sparse()
    ranker = ranker if ranker is not None else _default_ranker()
    llm = llm if llm is not None else llm_service
    embedder = embedder if embedder is not None else embedding_service

    from app.config import settings

    qa_deadline = Deadline(settings.qa_deadline_seconds)
    timings: dict[str, float] = {}
    started = time.monotonic()

    # 1. Encode query
    stage = time.monotonic()
    dense_query = embedder.embed_query(question)
    sparse_query = sparse.embed_query(question)
    _validate_sparse_query(sparse_query)
    timings["embed"] = _elapsed_ms(stage)

    # 2. Hybrid search
    stage = time.monotonic()
    candidates = store.hybrid_search(doc_id, run_id, dense_query, sparse_query)
    timings["search"] = _elapsed_ms(stage)

    models = _model_identities()
    fingerprint = candidates[0].get("index_fingerprint") if candidates else None

    if not candidates:
        timings["total"] = _elapsed_ms(started)
        return _not_found_response(
            "no_candidates",
            include_debug=include_debug,
            store=store,
            doc_id=doc_id,
            run_id=run_id,
            dense_query=dense_query,
            sparse_query=sparse_query,
            fused_candidates=0,
            reranked_candidates=0,
            context_ids=[],
            omitted_ids=[],
            timings=timings,
            models=models,
            fingerprint=None,
        )

    # 3. Rerank
    stage = time.monotonic()
    reranked = ranker.rerank(question, candidates)
    timings["rerank"] = _elapsed_ms(stage)

    # 4. Context budget selection (whole chunks, reranked order)
    stage = time.monotonic()
    selected, omitted = select_context(reranked, question)
    timings["select"] = _elapsed_ms(stage)
    context_ids = [chunk["chunk_index"] for chunk in selected]

    # 5. Structured draft (one generation call, shared deadline)
    stage = time.monotonic()
    draft = llm.generate_draft(question, selected, deadline=qa_deadline)
    timings["llm"] = _elapsed_ms(stage)

    repairs_used = 0
    verification_calls = 0

    if not draft.found:
        # Bounded answerability check: absence must be confirmed against the
        # selected context; if the evidence does answer the question, the
        # refusal becomes one bounded repair instead of a false absence.
        stage = time.monotonic()
        answerable = llm.check_answerability(question, selected, deadline=qa_deadline)
        verification_calls += 1
        timings["verify"] = _elapsed_ms(stage)
        if not answerable:
            timings["total"] = _elapsed_ms(started)
            return _not_found_response(
                "model_unanswerable",
                include_debug=include_debug,
                store=store,
                doc_id=doc_id,
                run_id=run_id,
                dense_query=dense_query,
                sparse_query=sparse_query,
                fused_candidates=len(candidates),
                reranked_candidates=len(reranked),
                context_ids=context_ids,
                omitted_ids=omitted,
                timings=timings,
                models=models,
                fingerprint=fingerprint,
                verification_calls=verification_calls,
            )
        repairs_used += 1
        draft = llm.repair_draft(
            question,
            selected,
            "фрагменты содержат ответ на вопрос; сформулируй утверждения",
            deadline=qa_deadline,
        )
        if not draft.found:
            raise EvidenceRejectedError(
                "Model refused twice while the context was judged answerable"
            )

    # 6. Semantic claim verification (+ at most one repair, shared budget)
    stage = time.monotonic()
    draft, repairs_used, verification_calls = _verify_with_bounded_repair(
        llm=llm,
        question=question,
        selected=selected,
        draft=draft,
        doc_id=doc_id,
        deadline=qa_deadline,
        repairs_used=repairs_used,
        verification_calls=verification_calls,
    )
    timings["verify"] = round(
        timings.get("verify", 0.0) + _elapsed_ms(stage), 3
    )

    # 7. Evidence authorization + server-side citation assembly
    stage = time.monotonic()
    answer, citations = assemble_answer(draft, selected, doc_id=doc_id)
    timings["assemble"] = _elapsed_ms(stage)
    timings["total"] = _elapsed_ms(started)
    cited_ids = [citation.chunk_index for citation in citations]

    debug = None
    if include_debug:
        debug = _build_debug(
            store=store,
            doc_id=doc_id,
            run_id=run_id,
            dense_query=dense_query,
            sparse_query=sparse_query,
            fused_candidates=len(candidates),
            reranked_candidates=len(reranked),
            context_ids=context_ids,
            cited_ids=cited_ids,
            omitted_ids=omitted,
            reason=None,
            timings=timings,
            models=models,
            fingerprint=fingerprint,
            verification_calls=verification_calls,
        )

    return AnswerResponse(
        answer=answer,
        found=True,
        citations=citations,
        debug=debug,
    )
