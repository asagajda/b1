"""Canonical chunking tests: exact offsets, pages, sections, invariants."""

import pytest
from langchain_core.documents import Document

from app.api.errors import NoExtractableTextError
from app.services.chunker import chunk_canonical_text
from app.services.ingestion import PageSpan

EXPECTED_KEYS = {
    "doc_id",
    "doc_title",
    "chunk_index",
    "page_from",
    "page_to",
    "section",
    "text",
    "char_start",
    "char_end",
    "ocr_used",
}


def make_canonical(page_texts: list[str]) -> tuple[str, list[PageSpan]]:
    parts, pages, pos = [], [], 0
    for i, text in enumerate(page_texts):
        pages.append(PageSpan(page=i + 1, char_start=pos, char_end=pos + len(text)))
        parts.append(text)
        pos += len(text) + 1
    return "\n".join(parts), pages


def assert_slicing_invariant(text, chunks):
    for chunk in chunks:
        start, end = chunk["char_start"], chunk["char_end"]
        assert 0 <= start < end
        assert text[start:end] == chunk["text"]
        assert chunk["page_from"] >= 1
        assert chunk["page_to"] >= chunk["page_from"]


def test_every_chunk_satisfies_slicing_invariant():
    body = "Пункт договора с условиями поставки и оплаты товара. " * 12
    text, pages = make_canonical([f"## Раздел 1\n\n{body}", body, f"## Раздел 2\n\n{body}"])
    chunks = chunk_canonical_text(text, pages, "doc-1", "Договор", chunk_size=200, chunk_overlap=40)

    assert len(chunks) > 3
    assert_slicing_invariant(text, chunks)
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))


def test_repeated_paragraphs_map_to_own_occurrences():
    para = "Identical repeated paragraph used for offset verification."
    text, pages = make_canonical(["## A\n\n" + "\n\n".join([para] * 3)])
    chunks = chunk_canonical_text(text, pages, "d", "t", chunk_size=80, chunk_overlap=20)

    assert_slicing_invariant(text, chunks)
    starts = [c["char_start"] for c in chunks]
    assert starts == sorted(starts)
    assert len(set(starts)) == len(starts)  # each occurrence maps to its own offset


def test_blank_line_runs_and_overlap_keep_slicing():
    text, pages = make_canonical(
        ["alpha " * 20 + "\n\n\n\n" + "beta " * 20 + "\n\n\n" + "gamma " * 20]
    )
    chunks = chunk_canonical_text(text, pages, "d", "t", chunk_size=150, chunk_overlap=40)
    assert len(chunks) > 1
    assert_slicing_invariant(text, chunks)


def test_heading_at_chunk_start_becomes_section():
    body = "Общие положения договора и порядок расчетов между сторонами. " * 8
    text, pages = make_canonical([f"## Введение\n\n{body}\n\n## Условия\n\n{body}"])
    chunks = chunk_canonical_text(text, pages, "d", "t", chunk_size=200, chunk_overlap=30)

    headed = [c for c in chunks if c["text"].startswith("## Условия")]
    assert headed, "expected a chunk starting exactly at the heading"
    assert all(c["section"] == "Условия" for c in headed)
    assert chunks[0]["section"] == "Введение"


def test_heading_at_offset_zero():
    text, pages = make_canonical(["# Договор\n\nТекст договора. " * 10])
    chunks = chunk_canonical_text(text, pages, "d", "t", chunk_size=100, chunk_overlap=20)
    assert chunks[0]["char_start"] == 0
    assert chunks[0]["section"] == "Договор"


def test_heading_inside_chunk_not_selected():
    text, pages = make_canonical(["## A\n\nshort body\n\n## B\n\nshort body"])
    chunks = chunk_canonical_text(text, pages, "d", "t", chunk_size=1000, chunk_overlap=50)
    assert len(chunks) == 1
    # The chunk starts at "## A"; "## B" appears later inside the same chunk.
    assert chunks[0]["section"] == "A"


def test_cross_page_chunk_reports_range():
    # Page one is one unsplittable piece; page two contains real newlines, so
    # the splitter sees many small pieces and the merge step combines page
    # one's piece with the first page-two lines into a boundary-crossing chunk.
    page_one = "alpha " * 30
    page_two = "\n".join(f"Beta line {i} content." for i in range(12))
    text, pages = make_canonical([page_one, page_two])
    chunks = chunk_canonical_text(text, pages, "d", "t", chunk_size=300, chunk_overlap=50)

    assert_slicing_invariant(text, chunks)
    crossing = [
        c
        for c in chunks
        if c["char_start"] < pages[1].char_start and c["char_end"] - 1 >= pages[1].char_start
    ]
    assert crossing, "expected a chunk crossing the page boundary"
    assert all(c["page_from"] == 1 and c["page_to"] == 2 for c in crossing)
    inside_second = [c for c in chunks if c["char_start"] >= pages[1].char_start]
    assert inside_second
    assert all(c["page_from"] == 2 and c["page_to"] == 2 for c in inside_second)


def test_whitespace_only_chunks_never_emitted():
    text, pages = make_canonical(["   \n\n   "])
    with pytest.raises(NoExtractableTextError):
        chunk_canonical_text(text, pages, "d", "t")

    text, pages = make_canonical(["real content here", "   "])
    chunks = chunk_canonical_text(text, pages, "d", "t", chunk_size=100, chunk_overlap=20)
    assert chunks
    assert all(c["text"].strip() for c in chunks)


def test_payload_keys_and_indices():
    text, pages = make_canonical(["Some body text that is long enough to split. " * 10])
    chunks = chunk_canonical_text(text, pages, "doc-9", "Title 9", chunk_size=120, chunk_overlap=30)

    assert chunks
    for i, chunk in enumerate(chunks):
        assert set(chunk.keys()) == EXPECTED_KEYS
        assert chunk["chunk_index"] == i
        assert chunk["doc_id"] == "doc-9"
        assert chunk["doc_title"] == "Title 9"


def test_invariant_violation_raises(monkeypatch):
    """If a future splitter returns wrong start indices, chunking must fail loudly."""

    class FakeSplitter:
        def __init__(self, *args, **kwargs):
            pass

        def create_documents(self, texts):
            return [Document(page_content="tampered content", metadata={"start_index": 0})]

    monkeypatch.setattr("app.services.chunker.RecursiveCharacterTextSplitter", FakeSplitter)
    text, pages = make_canonical(["real canonical text that does not match"])
    with pytest.raises(ValueError, match="slicing invariant"):
        chunk_canonical_text(text, pages, "d", "t")
