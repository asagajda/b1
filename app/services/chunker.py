"""Document chunking: split canonical text into chunks with page/section metadata."""

import re
import logging
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.api.errors import NoExtractableTextError
from app.config import settings
from app.services.ingestion import PageSpan

logger = logging.getLogger(__name__)

# Chunking/section algorithm identity: bump when the produced chunks, offsets,
# or section metadata change for identical input. Part of the index
# fingerprint, so a bump requires reindexing.
CHUNKER_ALGORITHM_VERSION = "offset-exact-v2-sections"

HEADER_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)

SPLIT_SEPARATORS = ["\n## ", "\n### ", "\n#### ", "\n\n", "\n", ". ", " ", ""]

# Conservative plain-text heading recognition (PDF text has no markdown):
# - numbered: a short standalone line opening with a section number of 1-2
#   digits (optionally dotted) — years and values never match;
# - short: 1-4 capitalized words (e.g. "Резюме", "Основные выводы").
# Both reject terminal sentence punctuation, and any line repeating more
# than twice in the document (watermarks, running headers) is never a
# heading. Recognition only READS the canonical text: chunk text, page
# spans, and offsets are unaffected.
_NUMBERED_HEADING_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,2})*\.?)\s+(\S.{0,77})$")
_SHORT_HEADING_MAX_WORDS = 4
_SHORT_HEADING_MAX_CHARS = 60
_TERMINAL_PUNCTUATION = (".", ",", ";", ":", "!", "?", "%")
_MAX_HEADING_OCCURRENCES = 2


def _is_short_heading(line: str) -> bool:
    if len(line) > _SHORT_HEADING_MAX_CHARS:
        return False
    words = line.split()
    if not 1 <= len(words) <= _SHORT_HEADING_MAX_WORDS:
        return False
    return all(word[0].isupper() for word in words)


def _plain_heading_spans(text: str) -> list[tuple[int, str]]:
    """Standalone plain-text headings as (offset, title), conservatively."""
    candidates: list[tuple[int, str]] = []
    offset = 0
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped and not stripped.endswith(_TERMINAL_PUNCTUATION):
            numbered = _NUMBERED_HEADING_RE.match(stripped)
            if numbered and any(ch.isalpha() for ch in numbered.group(2)):
                candidates.append((offset + line.index(stripped), stripped))
            elif _is_short_heading(stripped):
                candidates.append((offset + line.index(stripped), stripped))
        offset += len(line) + 1

    counts: dict[str, int] = {}
    for _, title in candidates:
        counts[title] = counts.get(title, 0) + 1
    return [
        (offset, title)
        for offset, title in candidates
        if counts[title] <= _MAX_HEADING_OCCURRENCES
    ]


def _heading_spans(text: str) -> list[tuple[int, str]]:
    """All headings as (offset, title), in document order.

    Markdown-style headings plus conservative plain-text recognition; on a
    tie the markdown heading wins (it is the explicit markup).
    """
    spans = [(m.start(), m.group(2).strip()) for m in HEADER_RE.finditer(text)]
    markdown_offsets = {offset for offset, _ in spans}
    spans.extend(
        (offset, title)
        for offset, title in _plain_heading_spans(text)
        if offset not in markdown_offsets
    )
    return sorted(spans)


def _section_at(headings: list[tuple[int, str]], char_start: int) -> str:
    """Title of the last heading at or before char_start ('' if none)."""
    section = ""
    for offset, title in headings:
        if offset <= char_start:
            section = title
        else:
            break
    return section


def _page_at(pages: list[PageSpan], pos: int) -> int:
    """Page containing pos; the inter-page separator maps to the next page."""
    for span in pages:
        if pos < span.char_end:
            return span.page
    return pages[-1].page if pages else 1


def chunk_canonical_text(
    text: str,
    pages: list[PageSpan],
    doc_id: str,
    doc_title: str,
    *,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[dict]:
    """Split canonical text into chunks with exact code-point offsets.

    Offsets come from the splitter's add_start_index metadata and are
    re-verified against the canonical text for every emitted chunk, so a
    splitter upgrade that changes offset semantics fails loudly here instead
    of corrupting citations downstream.
    """
    size = chunk_size if chunk_size is not None else settings.chunk_size
    overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        separators=SPLIT_SEPARATORS,
        length_function=len,
        add_start_index=True,
    )
    headings = _heading_spans(text)
    page_ocr = {span.page: span.ocr_used for span in pages}

    results: list[dict] = []
    for piece_doc in splitter.create_documents([text]):
        piece = piece_doc.page_content
        start = piece_doc.metadata.get("start_index", -1)
        if start < 0 or text[start : start + len(piece)] != piece:
            raise ValueError(f"chunk slicing invariant violated at offset {start}")
        if not piece.strip():
            continue  # whitespace-only chunks are rejected, never emitted
        end = start + len(piece)
        page_from = _page_at(pages, start)
        page_to = _page_at(pages, end - 1)
        results.append(
            {
                "doc_id": doc_id,
                "doc_title": doc_title,
                "chunk_index": len(results),
                "page_from": page_from,
                "page_to": page_to,
                "section": _section_at(headings, start),
                "text": piece,
                "char_start": start,
                "char_end": end,
                # Conservative provenance: any OCR'd page in range marks the chunk.
                "ocr_used": any(
                    page_ocr.get(page, False) for page in range(page_from, page_to + 1)
                ),
            }
        )

    if not results:
        raise NoExtractableTextError("Document produced no text chunks")

    logger.info(f"Created {len(results)} canonical chunks for document {doc_id}")
    return results
