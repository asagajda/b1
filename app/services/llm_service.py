"""LLM service: structured answer-draft generation via LangChain.

The model returns only claim text and evidence IDs (AnswerDraft); citation
assembly and authorization live in app.services.evidence. Generation is a
single structured call with deterministic settings. Provider construction
goes through build_chat_model (local Ollama by default, hosted
openai-compatible endpoints as an explicit option); transient provider
failures retry through the shared reliability wrapper (bounded attempts,
monotonic deadline, 503/504 mapping), while malformed output is a 502
LLM_OUTPUT_INVALID after exactly one call — never a silent repair loop.
"""

import logging

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from app.api.errors import LLMOutputInvalidError
from app.config import Settings, settings
from app.models.schemas import AnswerDraft
from app.services.reliability import Deadline, RetryPolicy, call_with_retry

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
Ты — ассистент для анализа документов. Отвечай строго по пронумерованным фрагментам контекста.

Формат ответа — JSON:
- found: true, если в контексте есть сведения для ответа, иначе false;
- claims: список утверждений ответа (пустой, если found=false).

Каждое утверждение:
- text: одно законченное утверждение на языке вопроса;
- evidence_ids: номера фрагментов [1..N], которые подтверждают это утверждение.

Правила:
1. Используй ТОЛЬКО информацию из фрагментов; ничего не добавляй от себя.
2. Каждое утверждение обязано ссылаться хотя бы на один фрагмент через evidence_ids.
3. Числа, проценты и суммы в утверждении должны точно совпадать с фрагментами.
4. Если сведений для ответа недостаточно, верни {"found": false, "claims": []}.
"""


def _build_context(chunks: list[dict]) -> str:
    """Format chunks as evidence-numbered fragments: [1] is evidence id 1."""
    parts = []
    for i, chunk in enumerate(chunks):
        location = f"стр. {chunk.get('page_from', '?')}"
        if chunk.get("section"):
            location += f", раздел: {chunk['section']}"
        parts.append(f"[{i + 1}] ({location})")
        parts.append(chunk.get("text", ""))
        parts.append("")
    return "\n".join(parts)


def build_chat_model(cfg: Settings, *, request_timeout: float | None = None) -> BaseChatModel:
    """Construct the chat model for the configured provider.

    Both adapters expose the same with_structured_output(AnswerDraft)
    contract. SDK-level retries are disabled/absent everywhere — the shared
    reliability wrapper owns retry policy. ``request_timeout`` bounds THIS
    attempt's client timeout (the caller passes
    ``min(configured, remaining_budget)``); it defaults to the configured
    per-attempt timeout. The API key is passed as a raw value only into the
    client constructor; it is never logged. Provider packages import lazily
    so this module loads without them.
    """
    timeout = cfg.llm_request_timeout_seconds if request_timeout is None else request_timeout
    if cfg.llm_provider == "openai-compatible":
        from langchain_openai import ChatOpenAI

        logger.info(
            "Initializing LLM: provider=openai-compatible model=%s base_url=%s",
            cfg.llm_model,
            cfg.llm_base_url,
        )
        return ChatOpenAI(
            model=cfg.llm_model,
            base_url=cfg.llm_base_url,
            api_key=cfg.llm_api_key.get_secret_value(),
            temperature=cfg.llm_temperature,
            max_tokens=cfg.llm_max_tokens,
            request_timeout=timeout,
            max_retries=0,  # SDK default is 2; the shared wrapper owns retries
        )

    from langchain_ollama import ChatOllama

    logger.info(
        "Initializing LLM: provider=ollama model=%s base_url=%s num_ctx=%d",
        cfg.llm_model,
        cfg.llm_base_url,
        cfg.llm_num_ctx,
    )
    return ChatOllama(
        model=cfg.llm_model,
        base_url=cfg.llm_base_url,
        temperature=cfg.llm_temperature,
        num_predict=cfg.llm_max_tokens,
        num_ctx=cfg.llm_num_ctx,
        # Per-attempt client timeout; the ollama client has no retry loop.
        sync_client_kwargs={"timeout": timeout},
    )


class LLMService:
    """Generate structured answer drafts with a chat model.

    ``chat_model`` is the test seam: any object whose
    ``with_structured_output(AnswerDraft)`` returns a runnable with
    ``invoke(messages)``. ``model_factory`` is the timeout-observing seam:
    a callable ``(attempt_timeout_seconds) -> structured runnable``. The
    production default builds a fresh provider client per attempt via
    build_chat_model with the attempt timeout bounded by the remaining QA
    budget, so a retry late in the budget cannot launch a full-length call.
    """

    def __init__(self, chat_model=None, model_factory=None):
        self._llm = chat_model
        self._factory = model_factory
        self._structured = None

    @property
    def llm(self):
        if self._llm is None:
            self._llm = build_chat_model(settings)
            logger.info("LLM initialized")
        return self._llm

    @property
    def structured(self):
        if self._structured is None:
            self._structured = self.llm.with_structured_output(AnswerDraft)
        return self._structured

    def _structured_for_attempt(self, attempt_timeout: float):
        """The structured runnable for one attempt, timeout-bounded."""
        if self._factory is not None:
            return self._factory(attempt_timeout)
        if self._llm is not None:
            # Injected deterministic double: the fake owns its behavior.
            return self.structured
        return build_chat_model(
            settings, request_timeout=attempt_timeout
        ).with_structured_output(AnswerDraft)

    def generate_draft(
        self, question: str, chunks: list[dict], *, deadline: Deadline | None = None
    ) -> AnswerDraft:
        """One structured generation call for the current question.

        Exactly two messages (system contract + context/question) — no
        conversation history. Transient provider failures (transport errors,
        selected 408/429/5xx) retry through the shared wrapper with a bounded
        attempt count and the outer QA deadline (a shared deadline may be
        injected so generation/verification/repair draw one budget); each
        attempt's provider timeout is min(configured, remaining budget), so
        no attempt outlives the deadline. Exhausted availability is a 503,
        an unmeetable wait a 504. OutputParserException, a None result,
        or a result that fails AnswerDraft validation all raise
        LLMOutputInvalidError after exactly one call — deterministic output
        failures are never retried. Non-retryable provider errors (401/403/
        422, schema) propagate untouched.
        """
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Фрагменты документа:\n{_build_context(chunks)}\n"
                    f"Вопрос: {question}"
                )
            ),
        ]
        qa_deadline = deadline if deadline is not None else Deadline(
            settings.qa_deadline_seconds
        )

        def _attempt(remaining: float):
            attempt_timeout = min(settings.llm_request_timeout_seconds, remaining)
            return self._structured_for_attempt(attempt_timeout).invoke(messages)

        try:
            result = call_with_retry(
                _attempt,
                policy=RetryPolicy.from_settings(),
                deadline=qa_deadline,
                pass_remaining=True,
            )
        except OutputParserException as exc:
            logger.warning(
                "Structured output parsing failed (%s, %d chars of messages)",
                type(exc).__name__,
                sum(len(m.content) for m in messages),
            )
            raise LLMOutputInvalidError() from exc

        if result is None:
            logger.warning("Structured output returned None")
            raise LLMOutputInvalidError()
        if not isinstance(result, AnswerDraft):
            try:
                result = AnswerDraft.model_validate(result)
            except ValidationError as exc:
                logger.warning("Structured output failed draft validation")
                raise LLMOutputInvalidError() from exc

        logger.info(
            "LLM draft: found=%s claims=%d", result.found, len(result.claims)
        )
        return result


# Singleton
llm_service = LLMService()
