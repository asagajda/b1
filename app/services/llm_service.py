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
from app.models.schemas import AnswerDraft, AnswerabilityResult, VerificationResult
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

VERIFICATION_PROMPT = """\
Ты — строгий проверяющий утверждений. Для каждого утверждения реши, подтверждено ли оно приведёнными для него фрагментами, и отвечает ли оно на вопрос.

Формат ответа — JSON:
- claims: ровно один вердикт на каждое утверждение;
- covers_all_claims: true, только если каждое утверждение полностью подтверждено.

Каждый вердикт:
- claim_id: номер утверждения;
- verdict: "supported", "unsupported" или "insufficient_evidence".

Проверяй: сущность, предикат, отрицание, модальность (вправе/обязан/может),
условия и исключения, временные рамки, числовые соотношения, а также то, что
утверждение отвечает именно на заданный вопрос. Не используй никакие знания
вне приведённых фрагментов.
"""

ANSWERABILITY_PROMPT = """\
Ты — проверяющий. Определи, содержат ли пронумерованные фрагменты сведения,
достаточные для ответа на вопрос. Не отвечай на вопрос сам.

Формат ответа — JSON: {"answerable": true} или {"answerable": false}.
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


def _build_verification_context(question: str, claims: list[dict]) -> str:
    """Format the verifier input: question plus per-claim cited evidence only.

    The verifier never sees unrelated context and cannot mint new evidence:
    each claim carries exactly the texts of the chunks it cited.
    """
    parts = [f"Вопрос: {question}", ""]
    for claim in claims:
        parts.append(f"Утверждение {claim['claim_id']}: {claim['text']}")
        parts.append("Фрагменты:")
        for text in claim["evidence"]:
            parts.append(f"- {text}")
        parts.append("")
    return "\n".join(parts)


def build_chat_model(
    cfg: Settings,
    *,
    request_timeout: float | None = None,
    max_tokens: int | None = None,
) -> BaseChatModel:
    """Construct the chat model for the configured provider.

    Both adapters expose the same with_structured_output(schema) contract.
    SDK-level retries are disabled/absent everywhere — the shared reliability
    wrapper owns retry policy. ``request_timeout`` bounds THIS attempt's
    client timeout (the caller passes ``min(configured, remaining_budget)``);
    ``max_tokens`` bounds the output budget (verification calls use a smaller
    one than generation). The API key is passed as a raw value only into the
    client constructor; it is never logged. Provider packages import lazily
    so this module loads without them.
    """
    timeout = cfg.llm_request_timeout_seconds if request_timeout is None else request_timeout
    output_budget = cfg.llm_max_tokens if max_tokens is None else max_tokens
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
            max_tokens=output_budget,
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
        num_predict=output_budget,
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

    def _chat_for_attempt(self, attempt_timeout: float, *, max_tokens: int | None = None):
        """The chat model for one attempt, timeout-bounded."""
        if self._factory is not None:
            return self._factory(attempt_timeout)
        if self._llm is not None:
            # Injected deterministic double: the fake owns its behavior.
            return self._llm
        return build_chat_model(
            settings, request_timeout=attempt_timeout, max_tokens=max_tokens
        )

    def _structured_call(
        self,
        *,
        messages: list,
        schema,
        deadline: Deadline | None,
        max_tokens: int | None = None,
    ):
        """One structured call with bounded retries and strict output handling.

        Transient provider failures (transport errors, selected 408/429/5xx)
        retry through the shared wrapper; each attempt's provider timeout is
        min(configured, remaining budget), so no attempt outlives the
        deadline. Exhausted availability is a 503, an unmeetable wait a 504.
        OutputParserException, a None result, or a result that fails schema
        validation all raise LLMOutputInvalidError after exactly one call —
        deterministic output failures are never retried. Non-retryable
        provider errors (401/403/422, schema) propagate untouched.
        """
        qa_deadline = deadline if deadline is not None else Deadline(
            settings.qa_deadline_seconds
        )

        def _attempt(remaining: float):
            attempt_timeout = min(settings.llm_request_timeout_seconds, remaining)
            return (
                self._chat_for_attempt(attempt_timeout, max_tokens=max_tokens)
                .with_structured_output(schema)
                .invoke(messages)
            )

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
        if not isinstance(result, schema):
            try:
                result = schema.model_validate(result)
            except ValidationError as exc:
                logger.warning("Structured output failed %s validation", schema.__name__)
                raise LLMOutputInvalidError() from exc
        return result

    def generate_draft(
        self, question: str, chunks: list[dict], *, deadline: Deadline | None = None
    ) -> AnswerDraft:
        """One structured generation call for the current question.

        Exactly two messages (system contract + context/question) — no
        conversation history. A shared deadline may be injected so
        generation/verification/repair draw one budget.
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
        result = self._structured_call(
            messages=messages, schema=AnswerDraft, deadline=deadline
        )
        logger.info(
            "LLM draft: found=%s claims=%d", result.found, len(result.claims)
        )
        return result

    def repair_draft(
        self,
        question: str,
        chunks: list[dict],
        feedback: str,
        *,
        deadline: Deadline | None = None,
    ) -> AnswerDraft:
        """One bounded repair generation with concise verifier feedback.

        The feedback carries claim IDs and verdicts only (never document
        text); the allowed evidence is the same original context.
        """
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Фрагменты документа:\n{_build_context(chunks)}\n"
                    f"Вопрос: {question}\n"
                    f"Предыдущий вариант ответа отклонён проверкой ({feedback}). "
                    f"Сформулируй ответ заново, строго по фрагментам."
                )
            ),
        ]
        result = self._structured_call(
            messages=messages, schema=AnswerDraft, deadline=deadline
        )
        logger.info(
            "LLM repair draft: found=%s claims=%d", result.found, len(result.claims)
        )
        return result

    def verify_claims(
        self, question: str, claims: list[dict], *, deadline: Deadline | None = None
    ) -> VerificationResult:
        """One bounded semantic verification call over per-claim evidence."""
        messages = [
            SystemMessage(content=VERIFICATION_PROMPT),
            HumanMessage(content=_build_verification_context(question, claims)),
        ]
        result = self._structured_call(
            messages=messages,
            schema=VerificationResult,
            deadline=deadline,
            max_tokens=settings.verification_max_tokens,
        )
        logger.info(
            "LLM verification: claims=%d covers_all=%s",
            len(result.claims),
            result.covers_all_claims,
        )
        return result

    def check_answerability(
        self, question: str, chunks: list[dict], *, deadline: Deadline | None = None
    ) -> bool:
        """One bounded answerability check over the selected context."""
        messages = [
            SystemMessage(content=ANSWERABILITY_PROMPT),
            HumanMessage(
                content=(
                    f"Фрагменты документа:\n{_build_context(chunks)}\n"
                    f"Вопрос: {question}"
                )
            ),
        ]
        result = self._structured_call(
            messages=messages,
            schema=AnswerabilityResult,
            deadline=deadline,
            max_tokens=settings.verification_max_tokens,
        )
        logger.info("LLM answerability: answerable=%s", result.answerable)
        return result.answerable


# Singleton
llm_service = LLMService()
