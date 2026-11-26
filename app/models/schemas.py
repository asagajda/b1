"""Pydantic models for API request/response validation."""

from pydantic import BaseModel, Field
from typing import Optional
from enum import Enum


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

class TaskStatusResponse(BaseModel):
    task_id: str
    status: TaskStatus
    doc_id: Optional[str] = None
    result: Optional[dict] = None
    error: Optional[str] = None


# === Question / Answer ===

class Citation(BaseModel):
    text: str
    page: int = Field(description="Page number (page_from)")
    page_to: Optional[int] = Field(default=None, description="End page if chunk spans multiple pages")
    section: str = Field(default="", description="Section header")
    chunk_index: int = Field(default=0)
    score: Optional[float] = Field(default=None, description="Reranker score")


class SearchDebug(BaseModel):
    dense_candidates: int = Field(description="Candidates from dense vector search")
    sparse_candidates: int = Field(description="Candidates from sparse (BM25) search")
    fused_candidates: int = Field(description="Total candidates after fusion")
    reranked_candidates: int = Field(description="Candidates after reranking")
    used_chunk_indices: list[int] = Field(description="Indices of chunks used in the answer")


class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    debug: bool = Field(default=False, description="Include diagnostic search information")


class AnswerResponse(BaseModel):
    answer: str
    found: bool
    citations: list[Citation] = Field(default_factory=list)
    debug: Optional[SearchDebug] = None
