"""LLM adapter and QA orchestration tests with deterministic fakes.

Catches: malformed structured output triggering hidden retry/repair calls,
history leaking into messages, technical failures downgraded to found=false,
uncited chunks leaking into citations, fabricated diagnostics (counts/IDs/
timings not derived from real operations), and the old marker-parsing path
surviving the migration. No real LLM, Qdrant, or torch imports.
"""

from types import SimpleNamespace

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage

from app.api.errors import (
    EvidenceRejectedError,
    LLMOutputInvalidError,
    QuestionTooLongError,
)
from app.config import settings
from app.models.schemas import NOT_FOUND_ANSWER, AnswerDraft, ClaimDraft
from app.services.llm_service import LLMService
from app.services.search import answer_question

QUESTION = "Какой срок оплаты?"


def _context():
    return [
        {
            "doc_id": "d1",
            "doc_title": "Договор",
            "chunk_index": 0,
            "page_from": 1,
            "page_to": 1,
            "section": "Предмет",
            "text": "Поставщик обязуется поставить товар.",
            "char_start": 0,
            "char_end": 38,
            "index_fingerprint": "fp-test",
            "_rerank_score": 0.91,
        },
        {
            "doc_id": "d1",
            "doc_title": "Договор",
            "chunk_index": 1,
            "page_from": 2,
            "page_to": 2,
            "section": "Оплата",
            "text": "Срок оплаты — 30 дней с даты поставки.",
            "char_start": 39,
            "char_end": 77,
            "index_fingerprint": "fp-test",
            "_rerank_score": 0.87,
        },
    ]


class FakeStructuredChat:
    """Deterministic stand-in for ChatOllama.with_structured_output(...)."""

    def __init__(self, result=None, exc=None):
        self._result = result
        self._exc = exc
        self.schema = None
        self.calls = []

    def with_structured_output(self, schema):
        self.schema = schema
        return self

    def invoke(self, messages):
        self.calls.append(list(messages))
        if self._exc is not None:
            raise self._exc
        return self._result


# === Adapter: LLMService.generate_draft ===


def test_valid_draft_returned_after_single_call():
    draft = AnswerDraft(
        found=True,
        claims=[ClaimDraft(text="Срок оплаты — 30 дней.", evidence_ids=[2])],
    )
    fake = FakeStructuredChat(result=draft)
    service = LLMService(chat_model=fake)

    out = service.generate_draft(QUESTION, _context())

    assert out is draft
    assert fake.schema is AnswerDraft
    assert len(fake.calls) == 1


def test_messages_contain_only_current_question():
    fake = FakeStructuredChat(result=AnswerDraft(found=False, claims=[]))
    service = LLMService(chat_model=fake)

    service.generate_draft(QUESTION, _context())

    (messages,) = fake.calls
    assert len(messages) == 2
    system, human = messages
    assert isinstance(system, SystemMessage)
    assert isinstance(human, HumanMessage)
    # The system prompt teaches the structured citation contract.
    assert "evidence_ids" in system.content
    # The question appears exactly once and only in the human message.
    assert sum(m.content.count(QUESTION) for m in messages) == 1
    # Context fragments are numbered as evidence IDs with their text.
    assert "[1]" in human.content and "[2]" in human.content
    assert "Поставщик обязуется поставить товар." in human.content
    assert "Срок оплаты — 30 дней с даты поставки." in human.content


def test_malformed_output_raises_without_second_call():
    fake = FakeStructuredChat(exc=OutputParserException("Invalid json output"))
    service = LLMService(chat_model=fake)

    with pytest.raises(LLMOutputInvalidError):
        service.generate_draft(QUESTION, _context())

    assert len(fake.calls) == 1, "no repair/retry generation call is allowed"


def test_none_result_raises():
    fake = FakeStructuredChat(result=None)
    service = LLMService(chat_model=fake)

    with pytest.raises(LLMOutputInvalidError):
        service.generate_draft(QUESTION, _context())

    assert len(fake.calls) == 1


def test_raw_dict_result_coerced_to_draft():
    fake = FakeStructuredChat(
        result={
            "found": True,
            "claims": [{"text": "Срок — 30 дней.", "evidence_ids": [2]}],
        }
    )
    service = LLMService(chat_model=fake)

    out = service.generate_draft(QUESTION, _context())

    assert isinstance(out, AnswerDraft)
    assert out.claims[0].evidence_ids == [2]


def test_raw_dict_violating_contract_rejected():
    fake = FakeStructuredChat(result={"found": True, "claims": []})
    service = LLMService(chat_model=fake)

    with pytest.raises(LLMOutputInvalidError):
        service.generate_draft(QUESTION, _context())

    assert len(fake.calls) == 1


def test_provider_errors_propagate_untouched():
    class ProviderDown(Exception):
        pass

    fake = FakeStructuredChat(exc=ProviderDown("connection refused"))
    service = LLMService(chat_model=fake)

    with pytest.raises(ProviderDown):
        service.generate_draft(QUESTION, _context())

    assert len(fake.calls) == 1


def test_marker_parsing_is_removed():
    import app.services.llm_service as module

    assert not hasattr(module, "parse_answer")
    assert not hasattr(module, "NO_INFO_MARKER")


# === Orchestration: answer_question ===


class FakeVectorStore:
    def __init__(self, candidates):
        self._candidates = candidates

    def hybrid_search(self, doc_id, run_id, dense_query, sparse_query, limit=None):
        return list(self._candidates)

    def branch_diagnostics(self, doc_id, run_id, dense_query, sparse_query):
        return {
            "dense_hits": 3,
            "sparse_hits": 2,
            "overlap": 1,
            "dense_top_score": 0.9,
            "sparse_top_score": 4.2,
            "dense_chunk_ids": [0, 1, 2],
            "sparse_chunk_ids": [1],
        }


class FakeEmbedder:
    def embed_query(self, text):
        return [0.1, 0.2, 0.3]


class FakeSparse:
    def embed_query(self, text):
        return SimpleNamespace(indices=[1], values=[1.0])


class FakeReranker:
    def rerank(self, query, candidates, top_k=None):
        return list(candidates)


class FakeLLM:
    """Deterministic LLM double: drafts plus the verification boundary.

    Defaults model a cooperative verifier (all claims supported, refusal
    confirmed unanswerable) so pre-verification orchestration tests keep
    their meaning; ``.calls`` records generation calls only.
    """

    def __init__(self, draft=None, exc=None, *, answerable=False, verification=None):
        self._draft = draft
        self._exc = exc
        self._answerable = answerable
        self._verification = verification
        self.calls = []
        self.verify_calls = []
        self.repair_calls = []
        self.answerability_calls = []

    def generate_draft(self, question, chunks, *, deadline=None):
        self.calls.append((question, list(chunks)))
        if self._exc is not None:
            raise self._exc
        return self._draft

    def verify_claims(self, question, claims, *, deadline=None):
        self.verify_calls.append((question, claims))
        if self._verification is not None:
            return self._verification
        from app.models.schemas import ClaimVerdict, ClaimVerification, VerificationResult

        return VerificationResult(
            claims=[
                ClaimVerification(claim_id=c["claim_id"], verdict=ClaimVerdict.SUPPORTED)
                for c in claims
            ],
            covers_all_claims=True,
        )

    def check_answerability(self, question, chunks, *, deadline=None):
        self.answerability_calls.append(question)
        return self._answerable

    def repair_draft(self, question, chunks, feedback, *, deadline=None):
        self.repair_calls.append(feedback)
        return self._draft


def _qa(candidates, llm, include_debug=True):
    return answer_question(
        doc_id="d1",
        run_id="r1",
        question=QUESTION,
        include_debug=include_debug,
        store=FakeVectorStore(candidates),
        sparse=FakeSparse(),
        ranker=FakeReranker(),
        llm=llm,
        embedder=FakeEmbedder(),
    )


def test_no_candidates_short_circuits_llm():
    llm = FakeLLM(draft=AnswerDraft(found=False, claims=[]))

    response = _qa([], llm)

    assert response.found is False
    assert response.answer == NOT_FOUND_ANSWER
    assert response.citations == []
    assert response.debug.reason == "no_candidates"
    assert llm.calls == [], "no candidates must prevent any generation call"
    # Diagnostics reflect the stages that actually ran.
    assert response.debug.context_chunk_ids == []
    assert response.debug.cited_chunk_ids == []
    assert response.debug.index_fingerprint is None
    assert set(response.debug.timings_ms) == {"embed", "search", "total"}
    assert response.debug.models == {
        "embedding": settings.embedding_model,
        "sparse": settings.sparse_model,
        "reranker": settings.reranker_model,
        "llm": settings.llm_model,
    }


def test_model_refusal_is_model_unanswerable():
    llm = FakeLLM(draft=AnswerDraft(found=False, claims=[]))

    response = _qa(_context(), llm)

    assert response.found is False
    assert response.answer == NOT_FOUND_ANSWER
    assert response.citations == []
    assert response.debug.reason == "model_unanswerable"
    assert len(llm.calls) == 1
    # The model saw both chunks; nothing was cited.
    assert response.debug.context_chunk_ids == [0, 1]
    assert response.debug.cited_chunk_ids == []
    assert response.debug.omitted_chunk_ids == []
    assert response.debug.index_fingerprint == "fp-test"
    assert "assemble" not in response.debug.timings_ms


def test_valid_draft_returns_only_cited_chunks():
    candidates = _context() + [
        {
            "doc_id": "d1",
            "doc_title": "Договор",
            "chunk_index": 2,
            "page_from": 3,
            "page_to": 3,
            "section": "Прочее",
            "text": "Адреса сторон указаны в приложении.",
            "char_start": 82,
            "char_end": 116,
            "_rerank_score": 0.5,
        }
    ]
    draft = AnswerDraft(
        found=True,
        claims=[ClaimDraft(text="Срок оплаты — 30 дней.", evidence_ids=[2])],
    )
    llm = FakeLLM(draft=draft)

    response = _qa(candidates, llm, include_debug=True)

    assert response.found is True
    assert response.answer == "Срок оплаты — 30 дней."
    assert len(response.citations) == 1
    citation = response.citations[0]
    assert citation.text == candidates[1]["text"]
    assert citation.page == 2
    assert citation.char_start == 39
    assert citation.char_end == 77
    assert citation.chunk_index == 1
    # Diagnostics: context/cited IDs are chunk indexes from actual operations.
    assert response.debug.context_chunk_ids == [0, 1, 2]
    assert response.debug.cited_chunk_ids == [1]
    assert response.debug.omitted_chunk_ids == []
    assert response.debug.reason is None
    assert response.debug.index_fingerprint == "fp-test"
    assert response.debug.dense_chunk_ids == [0, 1, 2]
    assert response.debug.sparse_chunk_ids == [1]
    assert set(response.debug.timings_ms) == {
        "embed",
        "search",
        "rerank",
        "select",
        "llm",
        "verify",
        "assemble",
        "total",
    }
    assert response.debug.verification_calls == 1
    assert all(ms >= 0 for ms in response.debug.timings_ms.values())
    # The model saw the full reranked context, in order.
    (_, seen_chunks), = llm.calls
    assert [c["chunk_index"] for c in seen_chunks] == [0, 1, 2]


def test_question_too_long_propagates_before_any_generation():
    llm = FakeLLM(draft=AnswerDraft(found=False, claims=[]))

    with pytest.raises(QuestionTooLongError):
        answer_question(
            doc_id="d1",
            run_id="r1",
            question="я" * 40000,
            include_debug=False,
            store=FakeVectorStore(_context()),
            sparse=FakeSparse(),
            ranker=FakeReranker(),
            llm=llm,
            embedder=FakeEmbedder(),
        )

    assert llm.calls == [], "over-budget questions must never reach the model"


def test_evidence_rejection_propagates_never_found_false():
    llm = FakeLLM(
        draft=AnswerDraft(
            found=True,
            claims=[ClaimDraft(text="Выдуманное утверждение.", evidence_ids=[99])],
        )
    )

    with pytest.raises(EvidenceRejectedError):
        _qa(_context(), llm)


def test_llm_output_invalid_propagates():
    llm = FakeLLM(exc=LLMOutputInvalidError())

    with pytest.raises(LLMOutputInvalidError):
        _qa(_context(), llm)


def test_debug_false_omits_debug():
    llm = FakeLLM(draft=AnswerDraft(found=False, claims=[]))

    response = _qa(_context(), llm, include_debug=False)

    assert response.debug is None


# === Adapter retry behavior: shared wrapper around the provider call ===


class FlakyStructuredChat:
    """Fails with queued exceptions, then returns the draft."""

    def __init__(self, failures, result):
        self._failures = list(failures)
        self._result = result
        self.calls = 0

    def with_structured_output(self, schema):
        return self

    def invoke(self, messages):
        self.calls += 1
        if self._failures:
            raise self._failures.pop(0)
        return self._result


def test_transient_provider_failure_is_retried_then_succeeds():
    import httpx

    draft = AnswerDraft(found=False, claims=[])
    fake = FlakyStructuredChat([httpx.ConnectTimeout("t")], result=draft)
    service = LLMService(chat_model=fake)

    out = service.generate_draft(QUESTION, _context())

    assert out is draft
    assert fake.calls == 2  # one transient failure, one success


def test_persistent_provider_failure_maps_to_503_after_exact_attempts():
    import httpx

    from app.api.errors import ServiceUnavailableError

    fake = FlakyStructuredChat(
        [httpx.ConnectTimeout("t")] * 10, result=AnswerDraft(found=False, claims=[])
    )
    service = LLMService(chat_model=fake)

    with pytest.raises(ServiceUnavailableError):
        service.generate_draft(QUESTION, _context())
    assert fake.calls == settings.retry_max_attempts


def test_malformed_output_is_never_retried():
    fake = FlakyStructuredChat(
        [OutputParserException("bad json")] * 5,
        result=AnswerDraft(found=False, claims=[]),
    )
    service = LLMService(chat_model=fake)

    with pytest.raises(LLMOutputInvalidError):
        service.generate_draft(QUESTION, _context())
    assert fake.calls == 1  # deterministic output failure: exactly one call


# === Remaining-budget propagation to the provider attempt timeout ===


class _FakeClock:
    def __init__(self):
        self.t = 1000.0

    def now(self):
        return self.t


def test_attempt_timeout_is_min_of_configured_and_remaining_budget():
    import httpx

    from app.services.reliability import Deadline

    draft = AnswerDraft(found=False, claims=[])
    timeouts = []
    clock = _FakeClock()

    def factory(timeout: float):
        timeouts.append(timeout)
        if len(timeouts) == 1:
            clock.t += 25.0  # the first attempt burns most of the budget
            return FakeStructuredChat(exc=httpx.ConnectTimeout("t"))
        return FakeStructuredChat(result=draft)

    service = LLMService(model_factory=factory)
    out = service.generate_draft(QUESTION, _context(), deadline=Deadline(30.0, now=clock.now))

    assert out is draft
    assert timeouts[0] == min(settings.llm_request_timeout_seconds, 30.0)
    # The second attempt may only use what is left of the budget.
    assert timeouts[1] == pytest.approx(5.0)


def test_default_path_builds_provider_with_remaining_bounded_timeout(monkeypatch):
    import app.services.llm_service as module

    draft = AnswerDraft(found=False, claims=[])
    seen_timeouts = []

    def spy_build(cfg, *, request_timeout=None, max_tokens=None):
        seen_timeouts.append(request_timeout)
        return FakeStructuredChat(result=draft)

    monkeypatch.setattr(module, "build_chat_model", spy_build)
    service = LLMService()  # no injected model: production construction path

    service.generate_draft(QUESTION, _context())

    expected = min(settings.llm_request_timeout_seconds, settings.qa_deadline_seconds)
    assert seen_timeouts == [expected]


def test_build_chat_model_applies_the_attempt_timeout_to_the_provider():
    import app.services.llm_service as module

    model = module.build_chat_model(settings, request_timeout=12.5)
    if settings.llm_provider == "openai-compatible":
        assert model.request_timeout == 12.5
    else:
        assert model.sync_client_kwargs["timeout"] == 12.5
