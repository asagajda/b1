"""Evidence authorization and server-side citation assembly.

The model supplies only claim text and integer evidence IDs (1-based
positions in the final reranked context it was shown). This module is the
single authority that turns a validated AnswerDraft into the public answer:

- every cited ID must address a chunk of the requested document with
  nonempty text, otherwise the draft is rejected (502 EVIDENCE_REJECTED);
- citation text/page/section/offsets are copied verbatim from the stored
  chunk payload — the model can never author location data;
- a conservative normalized numeric/unit check requires every numeric token
  of a claim to occur in the union of that claim's cited chunks.

Pure module: no LLM calls, no I/O, no heavy imports.
"""

import logging
import re

from pydantic import ValidationError

from app.api.errors import EvidenceRejectedError
from app.models.schemas import AnswerDraft, Citation

logger = logging.getLogger(__name__)

# Grouped number: digits with optional fixed-width (3) space/NBSP groups and
# an optional decimal part. Fixed-width groups keep matching linear — there
# are no nested or ambiguous quantifiers to backtrack on.
_GROUPED_NUMBER_RE = re.compile(r"\d+(?:[ \u00A0\u202F]\d{3})*(?:[.,]\d+)?")

_SPACES = " \u00A0\u202F"
_SUFFIX_UNITS = frozenset({"%", "₽", "$", "€"})
_PREFIX_UNITS = frozenset({"$", "€"})


def _numeric_tokens(text: str) -> set[tuple[str, str]]:
    """Canonical (number, unit) tokens of a text.

    Normalization: group separators (space/NBSP/narrow NBSP) removed, decimal
    comma becomes a dot. A unit is a single character immediately attached to
    the number (optionally after one space for suffix units). Unknown
    alphabetic units are ignored, reducing the token to its bare number on
    both the claim and the evidence side, so comparison stays consistent.
    """
    tokens: set[tuple[str, str]] = set()
    for match in _GROUPED_NUMBER_RE.finditer(text):
        number = match.group(0)
        for space in _SPACES:
            number = number.replace(space, "")
        number = number.replace(",", ".")

        unit = ""
        suffix_at = match.end()
        if suffix_at < len(text) and text[suffix_at] in _SPACES:
            suffix_at += 1
        if suffix_at < len(text) and text[suffix_at] in _SUFFIX_UNITS:
            unit = text[suffix_at]
        elif match.start() > 0 and text[match.start() - 1] in _PREFIX_UNITS:
            unit = text[match.start() - 1]
        tokens.add((number, unit))
    return tokens


def _check_numeric_support(claim_text: str, cited_chunks: list[dict]) -> None:
    """Every numeric token of the claim must occur in its cited evidence.

    Tokens are extracted per chunk and then unioned — chunk texts are never
    concatenated, so a number ending one chunk and a unit starting the next
    cannot synthesize support that no single chunk contains.
    """
    claim_tokens = _numeric_tokens(claim_text)
    if not claim_tokens:
        return
    supported: set[tuple[str, str]] = set()
    for chunk in cited_chunks:
        supported |= _numeric_tokens(chunk["text"])
    if claim_tokens - supported:
        raise EvidenceRejectedError(
            "Claim numbers or units are not supported by the cited evidence"
        )


def resolve_cited_chunk(
    evidence_id: int, context: list[dict], doc_id: str
) -> dict:
    """Authorize one cited evidence ID against the shown context.

    Public: the claim verifier resolves cited evidence through the same
    authority as citation assembly, so both reject identical drafts."""
    if not 1 <= evidence_id <= len(context):
        raise EvidenceRejectedError(
            f"Claim cites unknown evidence id {evidence_id}"
        )
    chunk = context[evidence_id - 1]
    if chunk.get("doc_id") != doc_id:
        raise EvidenceRejectedError(
            f"Evidence id {evidence_id} belongs to a different document"
        )
    if not str(chunk.get("text") or "").strip():
        raise EvidenceRejectedError(f"Evidence id {evidence_id} has no text")
    return chunk


def _citation_from_chunk(chunk: dict, evidence_id: int) -> Citation:
    try:
        return Citation(
            text=chunk["text"],
            page=chunk["page_from"],
            page_to=chunk.get("page_to"),
            section=chunk.get("section", ""),
            chunk_index=chunk["chunk_index"],
            char_start=chunk["char_start"],
            char_end=chunk["char_end"],
            score=chunk.get("_rerank_score"),
        )
    except (KeyError, ValidationError) as exc:
        raise EvidenceRejectedError(
            f"Evidence id {evidence_id} has incomplete location data"
        ) from exc


def assemble_answer(
    draft: AnswerDraft, context: list[dict], *, doc_id: str
) -> tuple[str, list[Citation]]:
    """Authorize a found draft and assemble the public answer + citations.

    ``context`` is the exact final reranked list the model was shown; evidence
    IDs are 1-based positions in it. Claims are joined with a newline in
    claim order; citations are deduplicated by chunk and ordered by first
    citation. Raises EvidenceRejectedError on any authorization failure —
    never downgrades to a not-found answer.
    """
    if not draft.found or not draft.claims:
        raise ValueError("assemble_answer requires a found draft with claims")

    answer_parts: list[str] = []
    citations: list[Citation] = []
    seen_chunk_indexes: set[int] = set()

    for claim in draft.claims:
        cited_chunks = [
            resolve_cited_chunk(evidence_id, context, doc_id)
            for evidence_id in claim.evidence_ids
        ]
        _check_numeric_support(claim.text, cited_chunks)
        answer_parts.append(claim.text)
        for chunk, evidence_id in zip(cited_chunks, claim.evidence_ids):
            chunk_index = chunk["chunk_index"]
            if chunk_index in seen_chunk_indexes:
                continue
            seen_chunk_indexes.add(chunk_index)
            citations.append(_citation_from_chunk(chunk, evidence_id))

    return "\n".join(answer_parts), citations
