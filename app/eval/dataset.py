"""Frozen evaluation dataset: strict JSONL loading and deterministic hashing.

Every row is a fully source-labeled case. Malformed rows fail with the file
path and 1-based line number — a broken dataset never degrades into partial
evaluation. Semantic review status is recorded per case and never upgraded
without an actual human review.
"""

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

CaseKind = Literal[
    "exact",
    "paraphrase",
    "multipart",
    "conditional",
    "absent",
    "isolation",
    "stateless",
]

# Kinds whose evidence is defined by absence; every other kind must point at
# gold evidence in the source document.
_GOLD_OPTIONAL_KINDS = {"absent", "stateless"}


class DatasetError(Exception):
    """A dataset row is malformed; the message names file and line."""


class GoldEvidence(BaseModel):
    model_config = {"extra": "forbid"}

    substring: str = Field(min_length=1)
    page: int = Field(ge=1)


class GoldSpan(BaseModel):
    """One labeled gold span for answer-citation coverage.

    ``alternatives`` are explicitly labeled acceptable alternative locations
    (substring + page — the same fact stated elsewhere in the document): any
    one of them, or the primary, in a returned citation covers the span.
    """

    model_config = {"extra": "forbid"}

    substring: str = Field(min_length=1)
    page: int = Field(ge=1)
    alternatives: list[GoldEvidence] = Field(default_factory=list)


class EvalCase(BaseModel):
    model_config = {"extra": "forbid"}

    case_id: str = Field(min_length=1)
    doc_fixture: str = Field(min_length=1)
    question: str = Field(min_length=1)
    expected_found: bool
    kind: CaseKind
    gold_evidence: GoldEvidence | None = None
    # Answer-citation coverage labels: every span must occur in at least one
    # returned citation on an accepted page. Defaults to [gold_evidence].
    gold_spans: list[GoldSpan] = Field(default_factory=list)
    required_facts: list[str] = Field(default_factory=list)
    # Isolation guards: literals from a sibling document that must NOT leak
    # into this document's answer.
    forbidden_facts: list[str] = Field(default_factory=list)
    semantic_review: str = "pending"

    @model_validator(mode="after")
    def gold_required_for_answerable_kinds(self) -> "EvalCase":
        if self.kind not in _GOLD_OPTIONAL_KINDS and self.gold_evidence is None:
            raise ValueError(f"kind={self.kind} requires gold_evidence")
        return self

    def coverage_spans(self) -> list[GoldSpan]:
        """The spans answer citations must cover (gold_spans or the primary)."""
        if self.gold_spans:
            return list(self.gold_spans)
        if self.gold_evidence is not None:
            return [
                GoldSpan(substring=self.gold_evidence.substring, page=self.gold_evidence.page)
            ]
        return []


def load_dataset(path) -> list[EvalCase]:
    """Load and validate every row, or fail naming file and line."""
    path = Path(path)
    cases: list[EvalCase] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as f:
        for line_number, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetError(
                    f"{path}: line {line_number}: invalid JSON: {exc.msg}"
                ) from exc
            try:
                case = EvalCase.model_validate(payload)
            except ValueError as exc:
                raise DatasetError(
                    f"{path}: line {line_number}: schema violation: {exc}"
                ) from exc
            if case.case_id in seen:
                raise DatasetError(
                    f"{path}: line {line_number}: duplicate case_id "
                    f"{case.case_id!r}"
                )
            seen.add(case.case_id)
            cases.append(case)
    return cases


def dataset_sha256(path) -> str:
    """SHA-256 of the exact dataset bytes — the report's dataset identity."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
