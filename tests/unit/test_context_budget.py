"""Context budget selector and configuration viability tests.

Catches: impossible num_ctx/max_tokens/safety configurations starting up,
over-budget chunks being truncated instead of omitted, selection drifting
from reranked order, omitted IDs going unrecorded, the system prompt /
message framing / output reservation being forgotten in the budget, and
overlong questions reaching the model instead of failing with 422.
"""

import pytest
from pydantic import ValidationError

from app.api.errors import QuestionTooLongError
from app.config import MIN_CONTEXT_TOKENS, Settings
from app.models.schemas import AnswerDraft
from app.services.llm_service import LLMService
from app.services.search import (
    _chunk_header,
    estimate_tokens,
    select_context,
)


def _chunk(chunk_index, text, page=1, section="Оплата"):
    return {
        "doc_id": "d1",
        "doc_title": "Договор",
        "chunk_index": chunk_index,
        "page_from": page,
        "page_to": page,
        "section": section,
        "text": text,
        "char_start": 0,
        "char_end": len(text),
    }


# === Configuration viability ===


def test_zero_budget_config_rejected():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, LLM_NUM_CTX=2048, LLM_MAX_TOKENS=2048)


def test_tiny_budget_config_rejected_at_boundary():
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            LLM_NUM_CTX=2048 + 256 + MIN_CONTEXT_TOKENS - 1,
            LLM_MAX_TOKENS=2048,
        )


def test_viable_budget_config_accepted_at_boundary():
    parsed = Settings(
        _env_file=None,
        LLM_NUM_CTX=2048 + 256 + MIN_CONTEXT_TOKENS,
        LLM_MAX_TOKENS=2048,
    )
    assert parsed.llm_num_ctx == 2048 + 256 + MIN_CONTEXT_TOKENS


def test_default_settings_remain_viable():
    parsed = Settings(_env_file=None)
    assert (
        parsed.llm_num_ctx - parsed.llm_max_tokens - parsed.context_safety_tokens
        >= MIN_CONTEXT_TOKENS
    )


# === Token estimation ===


def test_estimate_tokens_conservative_for_cyrillic():
    assert estimate_tokens("я" * 100) == 50
    assert estimate_tokens("") == 0
    assert estimate_tokens("abc") == 2  # ceil, never rounds down


# === Selection behavior ===


def _budget_for(*, extra: int) -> dict:
    """Explicit selector parameters with `extra` tokens of chunk headroom."""
    return {"num_ctx": 8192, "max_tokens": 2048, "safety_tokens": 256 + extra}


def test_whole_chunks_selected_in_reranked_order():
    chunks = [_chunk(5, "а" * 100), _chunk(2, "б" * 100), _chunk(9, "в" * 100)]

    selected, omitted = select_context(chunks, "вопрос", **_budget_for(extra=0))

    assert [c["chunk_index"] for c in selected] == [5, 2, 9]
    assert omitted == []


def test_over_budget_chunk_omitted_not_truncated():
    small_a = _chunk(0, "а" * 50)
    huge = _chunk(1, "б" * 12000)
    small_b = _chunk(2, "в" * 60)
    chunks = [small_a, huge, small_b]

    # Default budget fits the small chunks but not the 12000-char one.
    selected, omitted = select_context(chunks, "вопрос", **_budget_for(extra=0))

    assert [c["chunk_index"] for c in selected] == [0, 2]
    assert omitted == [1]
    # Texts are passed through byte-identical — never truncated to fit.
    assert selected[0]["text"] == small_a["text"]
    assert selected[1]["text"] == small_b["text"]


def test_omitted_chunk_recorded_even_when_later_chunks_fit():
    chunks = [_chunk(0, "а" * 50), _chunk(1, "б" * 12000), _chunk(2, "в" * 50)]

    selected, omitted = select_context(chunks, "вопрос", **_budget_for(extra=0))

    assert [c["chunk_index"] for c in selected] == [0, 2]
    assert omitted == [1]


def test_reservations_shrink_available_budget():
    chunk = _chunk(0, "а" * 100)
    question = "в" * 200

    # Generous budget: accepted.
    selected, _ = select_context([chunk], question, **_budget_for(extra=0))
    assert len(selected) == 1

    # Same question with a safety reserve grown past the headroom: rejected —
    # proves the safety/output/system reservations are actually subtracted.
    with pytest.raises(QuestionTooLongError):
        select_context(
            [chunk], question, num_ctx=8192, max_tokens=2048, safety_tokens=5600
        )


def test_long_question_rejected_with_422():
    chunk = _chunk(0, "а" * 100)

    with pytest.raises(QuestionTooLongError) as exc_info:
        select_context([chunk], "я" * 40000, **_budget_for(extra=0))

    assert exc_info.value.status_code == 422
    assert exc_info.value.code == "QUESTION_TOO_LONG"


def test_accepted_question_always_leaves_room_for_one_chunk():
    # The question-fit rule guarantees a nonempty selection for nonempty
    # candidates: the smallest chunk always fits after an accepted question.
    chunks = [_chunk(0, "а" * 2000), _chunk(1, "б" * 100)]
    question = "я" * 9000  # accepted, but leaves room only for the small chunk

    selected, omitted = select_context(chunks, question, **_budget_for(extra=0))

    assert [c["chunk_index"] for c in selected] == [1]
    assert omitted == [0]


def test_empty_candidates_return_empty_selection():
    selected, omitted = select_context([], "вопрос", **_budget_for(extra=0))

    assert selected == []
    assert omitted == []


# === Framing drift guard ===


class _RecordingChat:
    def __init__(self):
        self.messages = None

    def with_structured_output(self, schema):
        return self

    def invoke(self, messages):
        self.messages = list(messages)
        return AnswerDraft(found=False, claims=[])


def test_header_estimate_matches_adapter_format():
    # The selector prices the exact header line the LLM adapter will emit;
    # if the adapter's format drifts, this fails before budgets silently
    # underestimate.
    chunk = _chunk(3, "Срок оплаты — 30 дней.", page=7, section="Оплата")
    chat = _RecordingChat()
    LLMService(chat_model=chat).generate_draft("вопрос", [chunk])

    human = chat.messages[1].content
    assert _chunk_header(1, chunk) in human
