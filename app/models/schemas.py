"""Pydantic models for API request/response validation."""

from enum import Enum, StrEnum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

# The single fixed answer for genuine not-found outcomes (no candidates or a
# valid model refusal). Technical failures never use it.
NOT_FOUND_ANSWER = "В документе недостаточно сведений для ответа."


class TaskStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


# === Document upload / listing ===

class DocumentUploadResponse(BaseModel):
    doc_id: str
    title: str
    task_id: str
    status: TaskStatus = TaskStatus.PENDING
    status_url: str
    document_url: str


class DocumentInfo(BaseModel):
    doc_id: str
    title: str
    status: TaskStatus
    num_chunks: Optional[int] = None
    created_at: Optional[str] = None
    error: Optional[str] = None


class DocumentListResponse(BaseModel):
    documents: list[DocumentInfo]


# === Task status ===

class TaskInfo(BaseModel):
    task_id: str
    doc_id: str
    title: str
    status: TaskStatus
    created_at: Optional[str] = None


class TaskListResponse(BaseModel):
    tasks: list[TaskInfo]


class TaskStatusResponse(BaseModel):
    task_id: str
    status: TaskStatus
    doc_id: Optional[str] = None
    result: Optional[dict] = None
    error: Optional[str] = None


# === Structured generation (model output contract) ===

class ClaimDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    text: str = Field(min_length=1, max_length=1000)
    evidence_ids: list[int] = Field(min_length=1, max_length=4)


class AnswerDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    found: bool
    claims: list[ClaimDraft] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def claims_match_found(self):
        if self.found and not self.claims:
            raise ValueError("found answer requires claims")
        if not self.found and self.claims:
            raise ValueError("not-found answer cannot contain claims")
        return self


# === Claim verification (structured verifier output contract) ===


class ClaimVerdict(StrEnum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    INSUFFICIENT = "insufficient_evidence"


class ClaimVerification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_id: int = Field(ge=1)
    verdict: ClaimVerdict


class VerificationResult(BaseModel):
    """One verdict per generated claim; no free-form explanations."""

    model_config = ConfigDict(extra="forbid")

    claims: list[ClaimVerification] = Field(min_length=1)
    covers_all_claims: bool


class AnswerabilityResult(BaseModel):
    """Bounded answerability check over the selected context."""

    model_config = ConfigDict(extra="forbid")

    answerable: bool


# === Question / Answer (public contract) ===

class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, description="Exact source text of the chunk")
    page: int = Field(ge=1, description="Page number (page_from)")
    page_to: Optional[int] = Field(default=None, description="End page if chunk spans multiple pages")
    section: str = Field(default="", description="Section header")
    chunk_index: int = Field(default=0, ge=0)
    char_start: int = Field(ge=0, description="Start offset in canonical text")
    char_end: int = Field(gt=0, description="End offset in canonical text (exclusive)")
    score: Optional[float] = Field(default=None, description="Reranker score")

    @model_validator(mode="after")
    def offsets_and_pages_are_ordered(self):
        # text is validated, never transformed: citations must carry the exact
        # stored chunk text, so stripping is forbidden here.
        if not self.text.strip():
            raise ValueError("citation text must contain non-whitespace characters")
        if self.char_end <= self.char_start:
            raise ValueError("char_end must be greater than char_start")
        if self.page_to is not None and self.page_to < self.page:
            raise ValueError("page_to must not be less than page")
        return self


class SearchDebug(BaseModel):
    """Actual pipeline diagnostics — every count/ID derives from a real
    operation (branch probes run only when debug is requested; they never
    replace or alter the primary fused query)."""

    model_config = ConfigDict(extra="forbid")

    dense_hits: int = Field(default=0, description="Actual results returned by the dense vector branch")
    sparse_hits: int = Field(default=0, description="Actual results returned by the sparse (BM25) branch")
    overlap: int = Field(default=0, description="Chunks present in both branches")
    dense_top_score: Optional[float] = Field(default=None, description="Top raw score of the dense branch")
    sparse_top_score: Optional[float] = Field(default=None, description="Top raw score of the sparse branch")
    dense_chunk_ids: list[int] = Field(default_factory=list, description="chunk_index per dense-branch hit, score order")
    sparse_chunk_ids: list[int] = Field(default_factory=list, description="chunk_index per sparse-branch hit, score order")
    fused_candidates: int = Field(default=0, description="Total candidates after fusion")
    reranked_candidates: int = Field(default=0, description="Candidates after reranking")
    context_chunk_ids: list[int] = Field(default_factory=list, description="chunk_index of fragments sent to the model, reranked order")
    cited_chunk_ids: list[int] = Field(default_factory=list, description="chunk_index of fragments cited by the answer")
    omitted_chunk_ids: list[int] = Field(default_factory=list, description="chunk_index of reranked fragments omitted by the context budget")
    reason: Optional[str] = Field(
        default=None,
        description="Not-found outcome: no_candidates | model_unanswerable",
    )
    timings_ms: dict[str, float] = Field(default_factory=dict, description="Per-stage wall time from a monotonic clock")
    verification_calls: int = Field(default=0, ge=0, description="Bounded verifier/answerability calls made for this answer")
    models: dict[str, str] = Field(default_factory=dict, description="Model identities from settings (embedding/sparse/reranker/llm)")
    index_fingerprint: Optional[str] = Field(default=None, description="Index fingerprint copied from the stored chunk payloads")

    @model_validator(mode="after")
    def cited_is_subset_of_context(self):
        if not set(self.cited_chunk_ids) <= set(self.context_chunk_ids):
            raise ValueError("cited chunk IDs must be a subset of context chunk IDs")
        return self


class QuestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(..., min_length=1, max_length=2000)
    debug: bool = Field(default=False, description="Include diagnostic search information")


class AnswerResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    answer: str = Field(min_length=1)
    found: bool
    citations: list[Citation] = Field(default_factory=list)
    debug: Optional[SearchDebug] = None

    @model_validator(mode="after")
    def citations_match_found(self):
        if self.found and not self.citations:
            raise ValueError("found answer requires at least one citation")
        if not self.found and self.citations:
            raise ValueError("not-found answer cannot contain citations")
        return self

    @model_validator(mode="after")
    def absence_answer_is_exact(self):
        # Genuine absence is a fixed contract string; technical failures
        # (verifier/provider/timeout) never reach this schema as found=false.
        if not self.found and self.answer != NOT_FOUND_ANSWER:
            raise ValueError("not-found answer must be the fixed absence constant")
        if self.found and self.answer == NOT_FOUND_ANSWER:
            raise ValueError("found answer must not reuse the absence constant")
        return self
