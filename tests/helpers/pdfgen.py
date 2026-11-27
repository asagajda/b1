"""Generated PDF fixtures for ingestion tests.

Base-14 PDF fonts cannot round-trip Cyrillic through PyMuPDF text extraction
(broken ToUnicode with TEXT_ENCODING_CYRILLIC), and the test images ship no
TTF files, so generated fixtures use WinAnsi-representable text (including
non-ASCII é/ü/ß for Unicode coverage). Cyrillic end-to-end coverage stays
with the live tests over the real included Russian PDF.
"""

import pymupdf


def make_pdf(path, page_texts: list[str]) -> str:
    """Write a PDF with one page per entry in page_texts; '' makes a blank page."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text, fontsize=11)
    doc.save(str(path))
    doc.close()
    return str(path)


def make_numbered_pdf(path, n_pages: int) -> str:
    """Write an n-page PDF whose page i contains the literal marker 'Page i'."""
    filler = "Lorem ipsum dolor sit amet consectetur adipiscing elit sed do. "
    return make_pdf(path, [f"Page {i} content. " + filler * 6 for i in range(1, n_pages + 1)])


def make_mixed_pdf(path, pages: list[tuple[str, str]]) -> str:
    """Write a PDF mixing page kinds: ("text"|"scan"|"vector"|"blank", text).

    "scan" pages carry the text only as a rendered image (no text layer) —
    the deterministic stand-in for a scanned page. "vector" pages carry only
    drawn shapes. All pages are created before any content is added: PyMuPDF
    invalidates page objects on structural changes.
    """
    doc = pymupdf.open()
    for _ in pages:
        doc.new_page()
    for index, (kind, text) in enumerate(pages):
        page = doc.load_page(index)
        if kind == "text":
            page.insert_text((72, 72), text, fontsize=11)
        elif kind == "scan":
            source = pymupdf.open()
            scan_page = source.new_page(width=page.rect.width, height=page.rect.height)
            scan_page.insert_text((72, 72), text, fontsize=14)
            png = scan_page.get_pixmap(dpi=150).tobytes("png")
            source.close()
            page.insert_image(page.rect, stream=png)
        elif kind == "vector":
            shape = page.new_shape()
            shape.draw_rect(pymupdf.Rect(50, 50, 300, 300))
            shape.finish(color=(0, 0, 0), width=2)
            shape.commit()
        elif kind != "blank":
            raise ValueError(f"unknown page kind {kind!r}")
    doc.save(str(path))
    doc.close()
    return str(path)
