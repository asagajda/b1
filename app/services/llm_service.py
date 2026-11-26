"""LLM service: generate answers from context using LangChain + Ollama."""

import logging
from typing import Optional

from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from app.config import settings

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
Ты — ассистент для анализа документов. Отвечай на вопросы СТРОГО по предоставленному контексту из документа.

Правила:
1. Используй ТОЛЬКО информацию из предоставленного контекста.
2. Каждое утверждение в ответе должно подтверждаться фрагментом контекста.
3. Если в контексте нет информации для ответа на вопрос, начни ответ ровно с маркера [НЕТ_ИНФОРМАЦИИ] и кратко объясни, какой именно информации не хватает.
4. Не добавляй информацию из собственных знаний.
5. Отвечай на том же языке, на котором задан вопрос.
"""

NO_INFO_MARKER = "[НЕТ_ИНФОРМАЦИИ]"


def _build_context(chunks: list[dict]) -> str:
    """Format chunks into a numbered context block."""
    parts = []
    for i, chunk in enumerate(chunks):
        header = chunk.get("section", "")
        page = chunk.get("page_from", "?")
        text = chunk.get("text", "")
        parts.append(f"[Фрагмент {i + 1}] (стр. {page}" + (f"{', раздел: ' + header if header else ''})")
        parts.append(text)
        parts.append("")
    return "\n".join(parts)


class LLMService:
    """Generate answers using a chat LLM via LangChain."""

    def __init__(self):
        self._llm: Optional[ChatOllama] = None

    @property
    def llm(self) -> ChatOllama:
        if self._llm is None:
            logger.info(
                f"Initializing LLM: model={settings.llm_model}, "
                f"base_url={settings.llm_base_url}"
            )
            self._llm = ChatOllama(
                model=settings.llm_model,
                base_url=settings.llm_base_url,
                temperature=settings.llm_temperature,
                num_predict=settings.llm_max_tokens,
            )
            logger.info("LLM initialized")
        return self._llm

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=4, max=30),
        retry=retry_if_exception_type((ConnectionError, TimeoutError, Exception)),
        reraise=True,
    )
    def answer(self, question: str, chunks: list[dict]) -> str:
        """
        Generate an answer to a question based on the provided chunks.
        
        Returns the raw LLM response text.
        """
        context = _build_context(chunks)

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=(
                f"Контекст из документа:\n{context}\n\n"
                f"Вопрос: {question}\n\n"
                f"Ответ:"
            )),
        ]

        response = self.llm.invoke(messages)
        answer_text = response.content.strip()
        logger.info(f"LLM response length: {len(answer_text)} chars")
        return answer_text


def parse_answer(raw: str) -> tuple[bool, str]:
    """
    Parse LLM response to determine if the answer was found.
    
    Returns (found, clean_answer).
    """
    if NO_INFO_MARKER in raw:
        clean = raw.replace(NO_INFO_MARKER, "").strip()
        if not clean:
            clean = "В документе нет сведений, необходимых для ответа на вопрос."
        return False, clean
    return True, raw


# Singleton
llm_service = LLMService()
