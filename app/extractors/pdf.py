"""
pdf.py — Extract text pages from PDF files using pypdf.

Handles text-layer PDFs only. For image-only or scanned PDFs (no embedded text),
pypdf will return empty strings and the caller (_dispatch.py) automatically
falls back to Azure Document Intelligence if credentials are available.
"""

import io

from pypdf import PdfReader

from ._base import SourcePage


def extract(file_bytes: bytes) -> list[SourcePage]:
    """Extract text from each page of a PDF.

    Args:
        file_bytes: Raw PDF file content.

    Returns:
        One SourcePage per PDF page that contains extractable text.
        Pages with no text (blank pages, image-only pages) are skipped.
        Returns an empty list for fully scanned/image-only PDFs —
        the caller should then try doc_intel.extract() instead.
    """
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(SourcePage(text=text, page_number=i + 1))
    return pages
