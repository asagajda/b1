"""Public schema contract tests: question/answer invariants and bounds.

Catches: whitespace-only questions, conversation-history smuggling,
contradictory found/citations states, model-authored location fields,
shared mutable defaults, and missing citation offset bounds.
"""

import pytest
from pydantic import ValidationError

from app.models.schemas import (
    NOT_FOUND_ANSWER,
    AnswerDraft,
    AnswerResponse,
    AnswerabilityResult,
    Citation,
    ClaimDraft,
    ClaimVerdict,
    ClaimVerification,
    QuestionRequest,
    SearchDebug,
    VerificationResult,
)


def _citation(**over):
    base = {
        "text": "цитата",
        "page": 1,
        "page_to": 1,
        "section": "Раздел",
        "chunk_index": 0,
        "char_start": 0,
        "char_end": 6,
    }
    base.update(over)
    return Citation(**base)


def _claim(**over):
    base = {"text": "Ставка составляет 0.1%.", "evidence_ids": [1]}
    base.update(over)
    return ClaimDraft(**base)


# === QuestionRequest ===


def test_question_request_strips_and_keeps_debug_default():
    req = QuestionRequest(question="  Какой срок оплаты?  ")
    assert req.question == "Какой срок оплаты?"
    assert req.debug is False
    assert QuestionRequest(question="x" * 2000).question == "x" * 2000


def test_question_request_rejects_whitespace_only_and_overlong():
    for invalid in ("", "   ", "\u00a0", "x" * 2001):
        with pytest.raises(ValidationError):
            QuestionRequest(question=invalid)


def test_question_request_rejects_history_and_extra_fields():
    with pytest.raises(ValidationError):
        QuestionRequest(question="q", history=[{"role": "user", "content": "x"}])
    with pytest.raises(ValidationError):
        QuestionRequest(question="q", unexpected=1)


# === ClaimDraft / AnswerDraft (model output contract) ===


def test_claim_draft_valid_and_stripped():
    claim = _claim(text="  Ставка 0.1%.  ", evidence_ids=[1, 2])
    assert claim.text == "Ставка 0.1%."
    assert claim.evidence_ids == [1, 2]


def test_claim_draft_bounds():
    with pytest.raises(ValidationError):
        _claim(text="")
    with pytest.raises(ValidationError):
        _claim(text="   ")
    with pytest.raises(ValidationError):
        _claim(text="x" * 1001)
    assert _claim(text="x" * 1000).text == "x" * 1000
    with pytest.raises(ValidationError):
        _claim(evidence_ids=[])
    with pytest.raises(ValidationError):
        _claim(evidence_ids=[1, 2, 3, 4, 5])


def test_answer_draft_found_claims_invariant_both_directions():
    ok_found = AnswerDraft(found=True, claims=[_claim()])
    assert ok_found.found is True
    ok_refusal = AnswerDraft(found=False, claims=[])
    assert ok_refusal.claims == []

    with pytest.raises(ValidationError):
        AnswerDraft(found=True, claims=[])
    with pytest.raises(ValidationError):
        AnswerDraft(found=False, claims=[_claim()])
    with pytest.raises(ValidationError):
        AnswerDraft(found=True, claims=[_claim() for _ in range(9)])
    assert len(AnswerDraft(found=True, claims=[_claim() for _ in range(8)]).claims) == 8


def test_draft_rejects_model_authored_location_or_answer_fields():
    """The model must never author page/offset/answer fields (extra=forbid)."""
    with pytest.raises(ValidationError):
        _claim(page=3)
    with pytest.raises(ValidationError):
        _claim(char_start=0, char_end=10)
    with pytest.raises(ValidationError):
        AnswerDraft(found=False, claims=[], answer="свободный текст")


# === AnswerResponse / Citation (public contract) ===


def test_not_found_answer_string_is_fixed():
    assert NOT_FOUND_ANSWER == "В документе недостаточно сведений для ответа."


def test_not_found_response_requires_the_exact_absence_constant():
    ok = AnswerResponse(answer=NOT_FOUND_ANSWER, found=False)
    assert ok.answer == NOT_FOUND_ANSWER

    with pytest.raises(ValidationError):
        AnswerResponse(answer="В документе нет таких сведений.", found=False)
    with pytest.raises(ValidationError):
        AnswerResponse(answer=NOT_FOUND_ANSWER + " Уточните вопрос.", found=False)


def test_found_response_must_not_reuse_the_absence_constant():
    with pytest.raises(ValidationError):
        AnswerResponse(answer=NOT_FOUND_ANSWER, found=True, citations=[_citation()])


def test_answer_response_found_citations_invariant_both_directions():
    ok_found = AnswerResponse(answer="Ответ.", found=True, citations=[_citation()])
    assert ok_found.found is True
    ok_not_found = AnswerResponse(answer=NOT_FOUND_ANSWER, found=False)
    assert ok_not_found.citations == []

    with pytest.raises(ValidationError):
        AnswerResponse(answer="Ответ.", found=True, citations=[])
    with pytest.raises(ValidationError):
        AnswerResponse(answer=NOT_FOUND_ANSWER, found=False, citations=[_citation()])


def test_answer_response_rejects_blank_answer_and_strips():
    with pytest.raises(ValidationError):
        AnswerResponse(answer="   ", found=False)
    resp = AnswerResponse(answer="  Ответ.  ", found=True, citations=[_citation()])
    assert resp.answer == "Ответ."


def test_answer_response_default_citations_are_independent():
    first = AnswerResponse(answer=NOT_FOUND_ANSWER, found=False)
    second = AnswerResponse(answer=NOT_FOUND_ANSWER, found=False)

    first.citations.append(_citation())

    assert second.citations == []
    assert first.debug is None
    assert second.debug is None


def test_citation_offset_and_page_bounds():
    with pytest.raises(ValidationError):
        _citation(page=0)
    with pytest.raises(ValidationError):
        _citation(page_to=1, page=2)
    with pytest.raises(ValidationError):
        _citation(chunk_index=-1)
    with pytest.raises(ValidationError):
        _citation(char_start=-1)
    with pytest.raises(ValidationError):
        _citation(char_start=5, char_end=5)
    with pytest.raises(ValidationError):
        _citation(char_start=6, char_end=5)
    with pytest.raises(ValidationError):
        _citation(text="")
    with pytest.raises(ValidationError):
        _citation(text="   ")


def test_citation_valid_values_and_defaults():
    citation = Citation(text="quote", page=2, char_start=10, char_end=15)
    assert citation.page_to is None
    assert citation.section == ""
    assert citation.chunk_index == 0
    assert citation.score is None
    assert citation.char_start == 10
    assert citation.char_end == 15

    full = _citation(page=3, page_to=4, char_start=100, char_end=250)
    assert (full.page, full.page_to) == (3, 4)
    assert (full.char_start, full.char_end) == (100, 250)


# === SearchDebug diagnostics contract ===


def _debug(**overrides):
    base = {
        "dense_hits": 2,
        "sparse_hits": 1,
        "overlap": 1,
        "fused_candidates": 3,
        "reranked_candidates": 3,
    }
    base.update(overrides)
    return SearchDebug(**base)


def test_debug_cited_must_be_subset_of_context():
    ok = _debug(context_chunk_ids=[3, 1, 2], cited_chunk_ids=[1, 3])
    assert ok.cited_chunk_ids == [1, 3]

    with pytest.raises(ValidationError):
        _debug(context_chunk_ids=[1, 2], cited_chunk_ids=[4])
    with pytest.raises(ValidationError):
        _debug(context_chunk_ids=[], cited_chunk_ids=[1])


def test_debug_defaults_are_empty_and_independent():
    first = _debug()
    second = _debug()

    assert first.context_chunk_ids == []
    assert first.cited_chunk_ids == []
    assert first.omitted_chunk_ids == []
    assert first.dense_chunk_ids == []
    assert first.sparse_chunk_ids == []
    assert first.timings_ms == {}
    assert first.models == {}
    assert first.index_fingerprint is None

    first.context_chunk_ids.append(1)
    first.timings_ms["embed"] = 1.0
    assert second.context_chunk_ids == []
    assert second.timings_ms == {}


def test_debug_carries_actual_branch_ids_and_provenance():
    debug = _debug(
        dense_chunk_ids=[5, 2],
        sparse_chunk_ids=[2],
        omitted_chunk_ids=[9],
        timings_ms={"embed": 1.5, "total": 12.0},
        models={"llm": "qwen2.5:7b"},
        index_fingerprint="fp-test",
    )

    assert debug.dense_chunk_ids == [5, 2]
    assert debug.sparse_chunk_ids == [2]
    assert debug.omitted_chunk_ids == [9]
    assert debug.timings_ms["total"] == 12.0
    assert debug.models["llm"] == "qwen2.5:7b"
    assert debug.index_fingerprint == "fp-test"


# === Verification contracts (structured verifier output) ===


def test_verification_result_roundtrip_and_verdict_values():
    result = VerificationResult(
        claims=[
            ClaimVerification(claim_id=1, verdict=ClaimVerdict.SUPPORTED),
            ClaimVerification(claim_id=2, verdict=ClaimVerdict.UNSUPPORTED),
            ClaimVerification(claim_id=3, verdict=ClaimVerdict.INSUFFICIENT),
        ],
        covers_all_claims=False,
    )
    assert result.claims[0].verdict is ClaimVerdict.SUPPORTED
    assert result.claims[1].verdict.value == "unsupported"
    assert result.claims[2].verdict.value == "insufficient_evidence"


def test_verification_contracts_forbid_missing_and_extra_fields():
    with pytest.raises(ValidationError):
        VerificationResult(claims=[{"claim_id": 1}], covers_all_claims=True)
    with pytest.raises(ValidationError):
        VerificationResult(
            claims=[{"claim_id": 1, "verdict": "supported", "rationale": "..."}],
            covers_all_claims=True,
        )
    with pytest.raises(ValidationError):
        VerificationResult(claims=[{"claim_id": 1, "verdict": "supported"}])
    with pytest.raises(ValidationError):
        VerificationResult(
            claims=[{"claim_id": 1, "verdict": "supported"}],
            covers_all_claims=True,
            explanation="free-form prose is not part of the contract",
        )
    with pytest.raises(ValidationError):
        ClaimVerification(claim_id=0, verdict="supported")
    with pytest.raises(ValidationError):
        ClaimVerification(claim_id=1, verdict="maybe")


def test_answerability_result_is_a_strict_bool_contract():
    assert AnswerabilityResult(answerable=True).answerable is True
    with pytest.raises(ValidationError):
        AnswerabilityResult(answerable=True, reason="prose")
    with pytest.raises(ValidationError):
        AnswerabilityResult()
