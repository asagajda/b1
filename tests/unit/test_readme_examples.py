"""README API examples are machine-validated captured artifacts.

Every JSON fence designated with an ``<!-- api-example: <Schema> -->`` comment
must validate against the named public schema. The answer example must be
internally consistent: citation chunk IDs exactly equal debug.cited_chunk_ids,
every citation is complete (char_end - char_start == len(text) under the
project's code-point convention), and no editorial ellipsis is presented as
an exact canonical citation.
"""

import json
import re
from pathlib import Path

import pytest

from app.models.schemas import (
    AnswerResponse,
    DocumentListResponse,
    DocumentUploadResponse,
    TaskStatusResponse,
)

README = Path(__file__).resolve().parent.parent.parent / "README.md"

_SCHEMAS = {
    "DocumentUploadResponse": DocumentUploadResponse,
    "TaskStatusResponse": TaskStatusResponse,
    "AnswerResponse": AnswerResponse,
    "DocumentListResponse": DocumentListResponse,
}

_EXAMPLE_RE = re.compile(
    r"<!--\s*api-example:\s*(\w+)\s*-->\s*```json\s*(.*?)```",
    re.DOTALL,
)


def _examples() -> list[tuple[str, dict]]:
    text = README.read_text(encoding="utf-8")
    found = []
    for match in _EXAMPLE_RE.finditer(text):
        schema_name, payload = match.group(1), match.group(2)
        assert schema_name in _SCHEMAS, f"unknown example schema {schema_name}"
        found.append((schema_name, json.loads(payload)))
    return found


def test_readme_designates_every_public_example():
    names = {name for name, _ in _examples()}
    assert {
        "DocumentUploadResponse",
        "TaskStatusResponse",
        "AnswerResponse",
        "DocumentListResponse",
    } <= names, "upload, task status, answer, and document list examples required"


# AnswerResponse validates strictly (JSON types must match exactly — a string
# "false" is not a bool). The task/document schemas carry TaskStatus str-enum
# fields, whose JSON wire form is a plain string; they contain no bool fields,
# so standard validation loses nothing there.
_STRICT = {"AnswerResponse": True}


@pytest.mark.parametrize("schema_name,payload", _examples(), ids=lambda v: str(v)[:40])
def test_readme_example_validates_against_public_schema(schema_name, payload):
    _SCHEMAS[schema_name].model_validate(payload, strict=_STRICT.get(schema_name, False))


def test_answer_example_citations_match_debug_and_are_exact():
    answers = [p for name, p in _examples() if name == "AnswerResponse"]
    assert answers, "an answer example is required"
    for payload in answers:
        response = AnswerResponse.model_validate(payload, strict=True)
        if response.debug is not None and response.found:
            citation_ids = sorted(c.chunk_index for c in response.citations)
            assert citation_ids == sorted(response.debug.cited_chunk_ids), (
                "returned citation chunk IDs must exactly equal "
                "debug.cited_chunk_ids — no abridged citations"
            )
        for citation in response.citations:
            assert "…" not in citation.text and "..." not in citation.text, (
                "an editorial ellipsis is never an exact canonical citation"
            )
            assert citation.char_end - citation.char_start == len(citation.text), (
                "citation offsets must span exactly the citation text "
                "(code-point convention)"
            )
