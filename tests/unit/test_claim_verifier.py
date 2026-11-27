"""Bounded semantic claim verification: policy and pipeline integration.

Uses a deterministic scripted LLM double at the service boundary (never in
production branches). Catches: unsupported nonnumeric claims passing on
citation validity alone, swapped entities/modality/negation, omitted
conditions, irrelevant-but-valid citations, multipart answers with one bad
component, malformed/incomplete verifier output, verifier unavailability
disguised as absence, and unbounded repair loops.
"""

import pytest

from app.api.errors import EvidenceRejectedError, LLMOutputInvalidError, ServiceUnavailableError
from app.models.schemas import (
    NOT_FOUND_ANSWER,
    AnswerDraft,
    ClaimDraft,
    ClaimVerdict,
    ClaimVerification,
    VerificationResult,
)
from app.services.claim_verifier import (
    ClaimSupportRejected,
    build_verification_input,
    ensure_supported,
    validate_verification,
)
from app.services.search import answer_question
from tests.unit.test_llm_service import (
    FakeEmbedder,
    FakeReranker,
    FakeSparse,
    FakeVectorStore,
    _context,
)

QUESTION = "Какой срок оплаты?"


def _draft(*claims):
    return AnswerDraft(
        found=True,
        claims=[ClaimDraft(text=text, evidence_ids=ids) for text, ids in claims],
    )


def _verification(verdicts: dict[int, ClaimVerdict], covers: bool = True):
    return VerificationResult(
        claims=[
            ClaimVerification(claim_id=cid, verdict=verdict) for cid, verdict in verdicts.items()
        ],
        covers_all_claims=covers,
    )


def _supported(count: int):
    return _verification({i: ClaimVerdict.SUPPORTED for i in range(1, count + 1)})


class ScriptedLLM:
    """Deterministic double for the LLM service boundary."""

    def __init__(self, *, draft=None, verification=None, answerable=True, repair=None):
        self._draft = draft
        self._verification = verification
        self._answerable = answerable
        self._repair = repair
        self.draft_calls = []
        self.verify_calls = []
        self.repair_calls = []
        self.answerability_calls = []

    def generate_draft(self, question, chunks, *, deadline=None):
        self.draft_calls.append((question, list(chunks)))
        if isinstance(self._draft, Exception):
            raise self._draft
        return self._draft

    def verify_claims(self, question, claims, *, deadline=None):
        self.verify_calls.append((question, claims))
        if isinstance(self._verification, Exception):
            raise self._verification
        return self._verification

    def check_answerability(self, question, chunks, *, deadline=None):
        self.answerability_calls.append(question)
        return self._answerable

    def repair_draft(self, question, chunks, feedback, *, deadline=None):
        self.repair_calls.append(feedback)
        if isinstance(self._repair, Exception):
            raise self._repair
        return self._repair


def _qa(llm, candidates=None):
    return answer_question(
        doc_id="d1",
        run_id="r1",
        question=QUESTION,
        include_debug=True,
        store=FakeVectorStore(_context() if candidates is None else candidates),
        sparse=FakeSparse(),
        ranker=FakeReranker(),
        llm=llm,
        embedder=FakeEmbedder(),
    )


# === Policy unit tests (pure functions) ===


def test_build_verification_input_resolves_only_cited_evidence():
    context = _context()
    draft = _draft(("Срок оплаты — 30 дней.", [2]))

    claims = build_verification_input(draft, context, doc_id="d1")

    assert claims == [
        {
            "claim_id": 1,
            "text": "Срок оплаты — 30 дней.",
            "evidence": [context[1]["text"]],
        }
    ]


def test_build_verification_input_rejects_unknown_evidence():
    with pytest.raises(EvidenceRejectedError):
        build_verification_input(_draft(("Текст.", [99])), _context(), doc_id="d1")


def test_validate_verification_requires_exact_coverage():
    expected = {1, 2}
    validate_verification(_supported(2), expected_claim_ids=expected)

    with pytest.raises(LLMOutputInvalidError):
        validate_verification(_supported(1), expected_claim_ids=expected)  # missing id 2
    with pytest.raises(LLMOutputInvalidError):
        validate_verification(_supported(3), expected_claim_ids=expected)  # unknown id 3
    with pytest.raises(LLMOutputInvalidError):
        validate_verification(
            _verification({1: ClaimVerdict.SUPPORTED, 2: ClaimVerdict.SUPPORTED})
            .model_copy(update={"claims": [
                ClaimVerification(claim_id=1, verdict=ClaimVerdict.SUPPORTED),
                ClaimVerification(claim_id=1, verdict=ClaimVerdict.UNSUPPORTED),
            ]}),
            expected_claim_ids=expected,
        )  # duplicate id 1


def test_ensure_supported_accepts_full_support():
    ensure_supported(_supported(2))


def test_ensure_supported_rejects_unsupported_and_insufficient():
    with pytest.raises(ClaimSupportRejected):
        ensure_supported(_verification({1: ClaimVerdict.UNSUPPORTED}))
    with pytest.raises(ClaimSupportRejected):
        ensure_supported(_verification({1: ClaimVerdict.INSUFFICIENT}))
    # All verdicts supported but the answer as a whole is not covered.
    with pytest.raises(ClaimSupportRejected):
        ensure_supported(_supported(2).model_copy(update={"covers_all_claims": False}))


# === Pipeline integration: semantic rejection scenarios ===

# Each scenario is an adversarial draft the deterministic verifier marks
# unsupported: the pipeline must repair once, then fail closed — never
# return found=true on the strength of a valid citation alone.
_SCENARIOS = {
    # "Покупатель обязан оплатить" vs evidence "Поставщик поставляет":
    # subject/object swapped relative to the evidence.
    "swapped_subject_object": "Покупатель обязан поставить товар.",
    # Evidence says "не позднее 30 дней"; the claim drops the negation.
    "removed_negation": "Оплата производится позднее 30 дней с даты поставки.",
    # Evidence grants a right ("вправе"); the claim makes it an obligation.
    "modal_change_vprave_to_obyazan": "Покупатель обязан принять товар досрочно.",
    # Evidence: "30 дней, если иное не согласовано"; condition omitted.
    "omitted_material_condition": "Срок оплаты всегда составляет 30 дней.",
    # Correct number attached to the wrong entity.
    "numbers_on_wrong_entity": "Неустойка составляет 30 дней.",
    # The cited chunk is valid but irrelevant to the question asked.
    "irrelevant_valid_citation": "Адреса сторон указаны в приложении.",
    # Multipart answer where one component is unsupported.
    "multipart_one_unsupported": "Срок оплаты — 30 дней. Пени не предусмотрены.",
}


@pytest.mark.parametrize("scenario", sorted(_SCENARIOS))
def test_unsupported_claim_is_repaired_once_then_fails_closed(scenario):
    text = _SCENARIOS[scenario]
    draft = _draft((text, [1]))
    repaired = _draft((text, [1]))  # repair does not fix it
    llm = ScriptedLLM(
        draft=draft,
        verification=_verification({1: ClaimVerdict.UNSUPPORTED}),
        repair=repaired,
    )

    with pytest.raises(EvidenceRejectedError):
        _qa(llm)

    assert len(llm.repair_calls) == 1, "exactly one bounded repair attempt"
    assert len(llm.verify_calls) == 2, "the repaired draft is verified again"
    assert "1" in llm.repair_calls[0], "feedback names the unsupported claim"


def test_supported_paraphrase_is_accepted():
    draft = _draft(("Оплатить поставку нужно в течение 30 дней.", [2]))
    llm = ScriptedLLM(draft=draft, verification=_supported(1))

    response = _qa(llm)

    assert response.found is True
    assert response.answer == "Оплатить поставку нужно в течение 30 дней."
    assert len(response.citations) == 1
    assert llm.repair_calls == []


def test_successful_repair_returns_a_verified_found_answer():
    bad = _draft(("Пени не предусмотрены.", [1]))
    good = _draft(("Срок оплаты — 30 дней с даты поставки.", [2]))
    llm = ScriptedLLM(
        draft=bad,
        verification=_verification({1: ClaimVerdict.UNSUPPORTED}),
        repair=good,
    )
    # First verification rejects, second (of the repaired draft) supports.
    llm._verification = _verification({1: ClaimVerdict.UNSUPPORTED})
    responses = iter([_verification({1: ClaimVerdict.UNSUPPORTED}), _supported(1)])
    llm.verify_claims = lambda question, claims, *, deadline=None: (
        llm.verify_calls.append((question, claims)) or next(responses)
    )

    response = _qa(llm)

    assert response.found is True
    assert response.answer == "Срок оплаты — 30 дней с даты поставки."
    assert len(llm.repair_calls) == 1


def test_unrelated_nonnumeric_claim_rejected_after_verifier_integration():
    """Replaces the old evidence-layer expectation: a nonnumeric claim citing
    a valid chunk is no longer accepted on citation validity alone."""
    draft = _draft(("Ответ без чисел.", [1]))
    llm = ScriptedLLM(
        draft=draft,
        verification=_verification({1: ClaimVerdict.UNSUPPORTED}),
        repair=draft,
    )

    with pytest.raises(EvidenceRejectedError):
        _qa(llm)


def test_multipart_answer_with_one_unsupported_component_fails():
    draft = _draft(
        ("Срок оплаты — 30 дней.", [2]),
        ("Пени не предусмотрены.", [1]),
    )
    llm = ScriptedLLM(
        draft=draft,
        verification=_verification(
            {1: ClaimVerdict.SUPPORTED, 2: ClaimVerdict.UNSUPPORTED}
        ),
        repair=draft,
    )

    with pytest.raises(EvidenceRejectedError):
        _qa(llm)


# === Fail-closed verifier output handling ===


def test_missing_duplicate_or_unknown_verdict_ids_fail_closed():
    draft = _draft(("Первое.", [1]), ("Второе.", [2]))
    for bad in (
        _supported(1),  # missing claim 2
        _supported(3),  # unknown claim 3
        _verification({1: ClaimVerdict.SUPPORTED, 2: ClaimVerdict.SUPPORTED}).model_copy(
            update={
                "claims": [
                    ClaimVerification(claim_id=1, verdict=ClaimVerdict.SUPPORTED),
                    ClaimVerification(claim_id=1, verdict=ClaimVerdict.SUPPORTED),
                ]
            }
        ),  # duplicate claim 1
    ):
        llm = ScriptedLLM(draft=draft, verification=bad)
        with pytest.raises(LLMOutputInvalidError):
            _qa(llm)
        assert llm.repair_calls == [], "malformed output is not a repairable rejection"


def test_malformed_verifier_output_raises_not_found_false():
    llm = ScriptedLLM(
        draft=_draft(("Срок оплаты — 30 дней.", [2])),
        verification=LLMOutputInvalidError(),
    )

    with pytest.raises(LLMOutputInvalidError):
        _qa(llm)


def test_verifier_unavailability_is_a_technical_error_never_absence():
    llm = ScriptedLLM(
        draft=_draft(("Срок оплаты — 30 дней.", [2])),
        verification=ServiceUnavailableError(),
    )

    with pytest.raises(ServiceUnavailableError):
        _qa(llm)


# === No-answer validation (model-originated found=false) ===


def test_model_refusal_with_answerable_context_triggers_one_repair():
    repaired = _draft(("Срок оплаты — 30 дней с даты поставки.", [2]))
    llm = ScriptedLLM(
        draft=AnswerDraft(found=False, claims=[]),
        answerable=True,
        repair=repaired,
        verification=_supported(1),
    )

    response = _qa(llm)

    assert response.found is True
    assert len(llm.answerability_calls) == 1
    assert len(llm.repair_calls) == 1


def test_model_refusal_with_unanswerable_context_keeps_fixed_absence():
    llm = ScriptedLLM(
        draft=AnswerDraft(found=False, claims=[]),
        answerable=False,
    )

    response = _qa(llm)

    assert response.found is False
    assert response.answer == NOT_FOUND_ANSWER
    assert response.citations == []
    assert llm.repair_calls == []
    assert len(llm.verify_calls) == 0, "no claim verification without claims"


def test_model_refusal_repair_that_still_refuses_is_a_grounding_error():
    llm = ScriptedLLM(
        draft=AnswerDraft(found=False, claims=[]),
        answerable=True,
        repair=AnswerDraft(found=False, claims=[]),
    )

    with pytest.raises(EvidenceRejectedError):
        _qa(llm)


def test_no_candidates_absence_needs_no_model_calls():
    llm = ScriptedLLM(draft=AnswerDraft(found=False, claims=[]))

    response = _qa(llm, candidates=[])

    assert response.found is False
    assert response.answer == NOT_FOUND_ANSWER
    assert llm.draft_calls == []
    assert llm.answerability_calls == []
    assert llm.verify_calls == []


# === Repair budget ===


def test_zero_repair_budget_rejects_on_first_unsupported(monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "grounding_max_repairs", 0)
    draft = _draft(("Пени не предусмотрены.", [1]))
    llm = ScriptedLLM(
        draft=draft,
        verification=_verification({1: ClaimVerdict.UNSUPPORTED}),
    )

    with pytest.raises(EvidenceRejectedError):
        _qa(llm)

    assert llm.repair_calls == []
    assert len(llm.verify_calls) == 1


def test_verification_diagnostics_are_recorded():
    draft = _draft(("Срок оплаты — 30 дней.", [2]))
    llm = ScriptedLLM(draft=draft, verification=_supported(1))

    response = _qa(llm)

    assert "verify" in response.debug.timings_ms
    assert response.debug.verification_calls == 1
