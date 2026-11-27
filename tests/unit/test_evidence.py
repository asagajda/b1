"""Evidence authorization and server-side citation assembly (pure; no LLM).

Catches: foreign/unknown/out-of-context evidence IDs, cross-document
payloads, missing evidence text, citation field fabrication, citation
duplication, ordering drift, unsupported normalized numbers/units,
cross-chunk token synthesis, and pathological regex behavior.
"""

import time

import pytest

from app.api.errors import EvidenceRejectedError
from app.models.schemas import AnswerDraft, ClaimDraft
from app.services.evidence import _numeric_tokens, assemble_answer


def chunk(i, text, doc_id="d1", **over):
    base = {
        "doc_id": doc_id,
        "doc_title": "Договор поставки",
        "chunk_index": i,
        "page_from": i + 1,
        "page_to": i + 1,
        "section": f"Раздел {i + 1}",
        "text": text,
        "char_start": i * 100,
        "char_end": i * 100 + len(text),
        "_rerank_score": 0.9 - i * 0.1,
    }
    base.update(over)
    return base


def draft(*claims):
    return AnswerDraft(
        found=True,
        claims=[ClaimDraft(text=text, evidence_ids=ids) for text, ids in claims],
    )


def _assemble_one(claim_text, evidence_text):
    return assemble_answer(
        draft((claim_text, [1])), [chunk(0, evidence_text)], doc_id="d1"
    )


# === Authorization and assembly ===


def test_valid_multi_claim_assembly_uses_exact_payload_data():
    context = [
        chunk(0, "Стороны заключили договор поставки."),
        chunk(1, "Ставка неустойки составляет 0,1 % за день просрочки."),
        chunk(2, "Срок оплаты — тридцать дней с даты поставки."),
    ]
    d = draft(
        ("Неустойка составляет 0.1% за день просрочки.", [2]),
        ("Срок оплаты — тридцать дней.", [3, 1]),
    )

    answer, citations = assemble_answer(d, context, doc_id="d1")

    assert answer == (
        "Неустойка составляет 0.1% за день просрочки.\n"
        "Срок оплаты — тридцать дней."
    )
    # Deduped, first-cited order (claim order, then id order within a claim).
    assert [c.chunk_index for c in citations] == [1, 2, 0]

    first = citations[0]
    assert first.text == context[1]["text"]
    assert first.page == 2
    assert first.page_to == 2
    assert first.section == "Раздел 2"
    assert first.char_start == 100
    assert first.char_end == 100 + len(context[1]["text"])
    assert first.score == pytest.approx(0.8)


def test_unknown_and_out_of_range_ids_rejected():
    context = [chunk(0, "Первый фрагмент."), chunk(1, "Второй."), chunk(2, "Третий.")]
    for bad_id in (0, -3, 4, 99):
        with pytest.raises(EvidenceRejectedError):
            assemble_answer(draft(("Утверждение.", [bad_id])), context, doc_id="d1")


def test_cross_document_evidence_rejected():
    context = [chunk(0, "Свой фрагмент."), chunk(1, "Чужой фрагмент.", doc_id="other")]
    with pytest.raises(EvidenceRejectedError):
        assemble_answer(draft(("Утверждение.", [2])), context, doc_id="d1")


def test_uncited_foreign_chunk_does_not_block():
    context = [chunk(0, "Свой фрагмент."), chunk(1, "Чужой.", doc_id="other")]
    _, citations = assemble_answer(draft(("Утверждение.", [1])), context, doc_id="d1")
    assert [c.chunk_index for c in citations] == [0]


def test_missing_evidence_text_rejected():
    context = [chunk(0, "   ")]
    with pytest.raises(EvidenceRejectedError):
        assemble_answer(draft(("Утверждение.", [1])), context, doc_id="d1")


def test_incomplete_location_data_rejected():
    broken = chunk(0, "Фрагмент без офсетов.")
    del broken["char_end"]
    with pytest.raises(EvidenceRejectedError):
        assemble_answer(draft(("Утверждение.", [1])), [broken], doc_id="d1")


def test_duplicate_citations_deduped_in_first_cited_order():
    context = [chunk(0, "Общий фрагмент."), chunk(1, "Второй фрагмент.")]
    answer, citations = assemble_answer(
        draft(("Первое утверждение.", [1]), ("Второе утверждение.", [1, 2])),
        context,
        doc_id="d1",
    )
    assert [c.chunk_index for c in citations] == [0, 1]
    assert answer == "Первое утверждение.\nВторое утверждение."


def test_found_false_draft_is_a_programmer_error():
    with pytest.raises(ValueError):
        assemble_answer(
            AnswerDraft(found=False, claims=[]), [chunk(0, "Текст.")], doc_id="d1"
        )


# === Numeric / unit support ===


def test_numeric_comma_decimal_and_spaced_unit_supported():
    _, citations = _assemble_one("Ставка 0.1% годовых.", "ставка 0,1 % годовых")
    assert citations[0].text == "ставка 0,1 % годовых"
    _assemble_one("Ставка 0.1%.", "ставка 0,1\u00a0%")  # NBSP before unit


def test_numeric_nbsp_grouping_supported():
    _assemble_one("Сумма 1234567.89 ₽ превышена.", "сумма 1\u00a0234\u00a0567,89 ₽")
    _assemble_one("Сумма 1 234 567.89 ₽ превышена.", "сумма 1\u00a0234\u00a0567,89 ₽")


def test_numeric_altered_digits_rejected():
    with pytest.raises(EvidenceRejectedError):
        _assemble_one("Ставка 0.2% годовых.", "ставка 0,1 % годовых")


def test_numeric_claim_unit_unsupported_by_bare_evidence_rejected():
    with pytest.raises(EvidenceRejectedError):
        _assemble_one("Ставка 0.1% годовых.", "ставка 0.1 годовых")


def test_numeric_bare_claim_against_unit_evidence_rejected_conservative():
    with pytest.raises(EvidenceRejectedError):
        _assemble_one("Ставка 0.1 годовых.", "ставка 0,1 % годовых")


def test_numeric_currency_mismatch_rejected():
    with pytest.raises(EvidenceRejectedError):
        _assemble_one("Штраф 100 $.", "штраф 100 ₽")


def test_numeric_token_boundary_not_substring():
    # "0.1%" is a character-level substring of "10.1%" — only token-set
    # membership rejects this.
    with pytest.raises(EvidenceRejectedError):
        _assemble_one("Ставка 0.1%.", "ставка 10.1%")


def test_numeric_per_claim_union_isolation():
    context = [chunk(0, "Ставка 0,1 %."), chunk(1, "Срок 30 дней.")]
    # The claim cites only chunk 2; the percentage in chunk 1 must not
    # support it (per-claim union, never a global context union).
    with pytest.raises(EvidenceRejectedError):
        assemble_answer(
            draft(("Ставка 0.1% и срок 30 дней.", [2])), context, doc_id="d1"
        )


def test_numeric_no_cross_chunk_token_synthesis():
    # "0,1" ends chunk 1 and "%" starts chunk 2: concatenation would
    # synthesize a token that no single chunk supports.
    context = [chunk(0, "Ставка составляет 0,1"), chunk(1, "% годовых.")]
    with pytest.raises(EvidenceRejectedError):
        assemble_answer(draft(("Ставка 0.1%.", [1, 2])), context, doc_id="d1")


def test_numeric_layer_alone_passes_nonnumeric_claims():
    """The deterministic numeric layer is defense-in-depth only: an unrelated
    nonnumeric claim passes it. Semantic rejection after verifier integration
    is asserted in tests/unit/test_claim_verifier.py
    (test_unrelated_nonnumeric_claim_rejected_after_verifier_integration)."""
    _assemble_one("Ответ без чисел.", "совершенно другой текст")


def test_numeric_unknown_alpha_unit_consistent_on_both_sides():
    _assemble_one("Диаметр 100 мм.", "диаметр 100 мм")


def test_numeric_extractor_terminates_on_pathological_input():
    pathological = "1 " * 100_000 + "x"
    start = time.monotonic()
    tokens = _numeric_tokens(pathological)
    elapsed = time.monotonic() - start
    assert elapsed < 5.0, f"extractor too slow: {elapsed:.2f}s"
    assert ("1", "") in tokens
