"""Document chunking: split markdown into chunks with page/section metadata."""

import re
import logging
from typing import Optional
from langchain.text_splitter import RecursiveCharacterTextSplitter

from app.config import settings

logger = logging.getLogger(__name__)

PAGE_MARKER_RE = re.compile(r"<!--\s*page:(\d+)\s*-->")
HEADER_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)


def _build_char_to_page_map(text: str) -> list[tuple[int, int]]:
    """Build a sorted list of (char_offset, page_number) from page markers."""
    markers = []
    for m in PAGE_MARKER_RE.finditer(text):
        markers.append((m.start(), int(m.group(1))))
    return markers


def _get_page_at(char_pos: int, markers: list[tuple[int, int]]) -> int:
    """Return the page number for a given character position."""
    page = 1
    for offset, pg in markers:
        if offset <= char_pos:
            page = pg
        else:
            break
    return page


def _get_section_at(text: str, char_pos: int) -> str:
    """Return the last header before char_pos."""
    prefix = text[:char_pos]
    headers = list(HEADER_RE.finditer(prefix))
    if headers:
        return headers[-1].group(2).strip()
    return ""


def chunk_markdown(markdown_text: str, doc_id: str, doc_title: str) -> list[dict]:
    """
    Split markdown text into chunks with metadata.
    
    Returns a list of dicts with keys:
        doc_id, doc_title, chunk_index, page_from, page_to,
        section, text, char_start, char_end
    """
    # Remove page markers from text used for splitting, but keep the map
    markers = _build_char_to_page_map(markdown_text)

    # Build clean text (without page markers) and a mapping from clean_pos → original_pos
    clean_parts = []
    clean_to_orig = []
    last_end = 0

    for m in PAGE_MARKER_RE.finditer(markdown_text):
        # Add text before this marker
        segment = markdown_text[last_end:m.start()]
        clean_parts.append(segment)
        for i in range(len(segment)):
            clean_to_orig.append(last_end + i)
        last_end = m.end()
        # Skip the marker itself (and trailing newline if present)
        if last_end < len(markdown_text) and markdown_text[last_end] == "\n":
            last_end += 1

    # Remaining text after last marker
    segment = markdown_text[last_end:]
    clean_parts.append(segment)
    for i in range(len(segment)):
        clean_to_orig.append(last_end + i)

    clean_text = "".join(clean_parts)

    # Split using LangChain
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n## ", "\n### ", "\n#### ", "\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    # Use split with metadata tracking via character offsets
    # We manually track offsets by splitting sequentially
    chunks_raw = _split_with_offsets(clean_text, settings.chunk_size, settings.chunk_overlap)

    results = []
    for idx, (char_start, char_end, text) in enumerate(chunks_raw):
        # Map clean positions back to original positions for page lookup
        orig_start = clean_to_orig[char_start] if char_start < len(clean_to_orig) else 0
        orig_end = clean_to_orig[min(char_end - 1, len(clean_to_orig) - 1)] if clean_to_orig else 0

        page_from = _get_page_at(orig_start, markers)
        page_to = _get_page_at(orig_end, markers)
        section = _get_section_at(clean_text, char_start)

        results.append({
            "doc_id": doc_id,
            "doc_title": doc_title,
            "chunk_index": idx,
            "page_from": page_from,
            "page_to": page_to,
            "section": section,
            "text": text.strip(),
            "char_start": char_start,
            "char_end": char_end,
        })

    logger.info(f"Created {len(results)} chunks for document {doc_id}")
    return results


def _split_with_offsets(
    text: str, chunk_size: int, overlap: int
) -> list[tuple[int, int, str]]:
    """
    Split text into chunks respecting paragraph boundaries where possible.
    Returns list of (start_offset, end_offset, chunk_text).
    """
    if not text.strip():
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n## ", "\n### ", "\n#### ", "\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    # Split and track positions
    chunks = []
    start = 0
    remaining = text

    while remaining.strip():
        # Take a chunk
        sub_parts = splitter.split_text(remaining[:chunk_size * 2])
        if not sub_parts:
            break

        chunk_text = sub_parts[0]
        if not chunk_text.strip():
            break

        # Find the actual position of this chunk in the remaining text
        pos = remaining.find(chunk_text)
        if pos == -1:
            # Fallback: take chunk_size characters
            chunk_text = remaining[:chunk_size]
            pos = 0

        abs_start = start + pos
        abs_end = abs_start + len(chunk_text)

        chunks.append((abs_start, abs_end, chunk_text))

        # Advance by chunk_size - overlap
        advance = len(chunk_text) - overlap
        if advance <= 0:
            advance = len(chunk_text)
        
        remaining = remaining[advance:]
        start += advance

        if len(remaining) <= overlap:
            break

    return chunks
