"""PDF parsing: convert PDF to Markdown with page markers using pymupdf4llm."""

import logging
import fitz  # PyMuPDF
import pymupdf4llm

logger = logging.getLogger(__name__)


def pdf_to_markdown(file_path: str) -> str:
    """
    Convert a PDF file to Markdown with page markers.
    
    Each page is preceded by <!-- page:N --> where N is 1-indexed.
    This allows downstream chunking to track page numbers.
    """
    doc = fitz.open(file_path)
    num_pages = len(doc)
    logger.info(f"Parsing PDF: {num_pages} pages")

    parts = []
    for page_num in range(num_pages):
        try:
            page_md = pymupdf4llm.to_markdown(doc, pages=[page_num])
        except Exception as e:
            logger.warning(f"Failed to parse page {page_num + 1}: {e}")
            page_md = ""
        parts.append(f"<!-- page:{page_num + 1} -->\n{page_md}\n")

    doc.close()
    full_md = "\n".join(parts)
    logger.info(f"Markdown generated: {len(full_md)} characters")
    return full_md
