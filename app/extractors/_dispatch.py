"""
_dispatch.py — Route raw file bytes to the correct extractor by file extension.

Why a separate module?
──────────────────────
The dispatch logic needs to be accessible from two places:
  1. __init__.py — exposes dispatch_bytes as the public API for callers like ingest.py.
  2. blob.py / sharepoint.py — after downloading a file, they need to dispatch to
     the right extractor based on the file's extension.

If dispatch_bytes lived in __init__.py, blob.py and sharepoint.py importing it
would create a circular import (blob.py → __init__.py → blob.py).  Placing it
here breaks the cycle: both __init__.py and blob.py import directly from _dispatch.

Supported file types
────────────────────
Extensions are mapped to a source_type label that is stored in the Azure AI
Search index.  The label is what appears in citations shown to users, so it
should be human-recognisable ("pdf" not "application/pdf").

    File extension(s)           → source_type stored in index
    ────────────────────────────────────────────────────────
    .pdf                        → "pdf"   (or "doc_intel" if scanned/image-only)
    .docx                       → "docx"
    .pptx                       → "pptx"
    .xlsx                       → "xlsx"
    .txt / .md / .markdown / .csv → "txt"
    .jpg / .jpeg / .png / .tiff / .bmp / .webp → "doc_intel"

Scanned PDF fallback
────────────────────
pypdf can only extract text from PDFs that have an embedded text layer (i.e. PDFs
created digitally, or OCR'd PDFs).  Scanned PDFs — where each page is a rasterised
image — have no text layer and pypdf returns empty strings.

When pdf.extract() returns an empty list AND Azure Document Intelligence credentials
are available in settings, dispatch_bytes automatically re-submits the PDF bytes to
doc_intel.extract() and records the source_type as "doc_intel".  This fallback is
transparent: callers (ingest.py) don't need to know which path was taken.

If DI credentials are absent and pypdf returned nothing, the empty list is returned
and the ingestion produces 0 chunks.  The UI will show "0 chunks" and the user
can configure DI credentials to fix it.
"""

from ._base import SourcePage

# Maps each supported lowercase file extension to its source_type label.
# The label is stored in the Azure AI Search index and shown in user-facing citations.
EXTENSION_TO_TYPE: dict[str, str] = {
    # Text-layer PDFs → pypdf; scanned PDFs → falls back to Document Intelligence.
    "pdf":      "pdf",
    # Microsoft Office formats
    "docx":     "docx",
    "pptx":     "pptx",
    "xlsx":     "xlsx",
    # Plain text variants — all decoded and returned as a single page.
    "txt":      "txt",
    "md":       "txt",
    "markdown": "txt",
    "csv":      "txt",
    # Image formats — require Azure Document Intelligence; no text layer to extract.
    "jpg":      "doc_intel",
    "jpeg":     "doc_intel",
    "png":      "doc_intel",
    "tiff":     "doc_intel",
    "bmp":      "doc_intel",
    "webp":     "doc_intel",
}

# Immutable set of all extensions for fast membership checks and UI display.
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(EXTENSION_TO_TYPE)


def dispatch_bytes(
    file_bytes: bytes,
    filename: str,
    di_endpoint: str | None = None,
    di_key: str | None = None,
) -> tuple[list[SourcePage], str]:
    """Route file bytes to the appropriate extractor based on the file extension.

    This is the single entry point for all file-based sources.  callers pass
    raw bytes and a filename; this function handles format detection and
    delegates to the correct extractor module.

    Args:
        file_bytes:  Raw bytes of the file to process.  Must be the complete
                     file — partial reads will produce corrupt results.
        filename:    Original filename, used solely to determine the file type
                     via its extension.  Case-insensitive.
        di_endpoint: Optional Azure Document Intelligence resource endpoint.
                     Required when processing image files (.jpg, .png, etc.) or
                     as a fallback for scanned PDFs with no text layer.
        di_key:      Optional Azure Document Intelligence API key.
                     Must be provided together with di_endpoint.

    Returns:
        A tuple of (pages, source_type) where:
          pages:       list[SourcePage] produced by the chosen extractor.
                       May be empty if the file has no extractable text.
          source_type: string label stored in the search index
                       (e.g. "pdf", "docx", "doc_intel").

    Raises:
        ValueError: If the file extension is not in SUPPORTED_EXTENSIONS,
                    or if an image file is submitted without DI credentials.
    """
    # Extract the extension — everything after the last dot, lowercased.
    # Files with no dot (e.g. "Makefile") produce an empty string and will
    # raise ValueError via the unsupported-extension path below.
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""

    if ext not in EXTENSION_TO_TYPE:
        raise ValueError(
            f"Unsupported file type '.{ext}'. "
            f"Supported extensions: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    source_type = EXTENSION_TO_TYPE[ext]

    # ── PDF ───────────────────────────────────────────────────────────────────
    if source_type == "pdf":
        from .pdf import extract
        pages = extract(file_bytes)
        # Automatic fallback: if pypdf produced nothing (scanned/image-only PDF)
        # and Document Intelligence credentials are available, re-process with DI.
        if not pages and di_endpoint and di_key:
            from .doc_intel import extract as di_extract
            return di_extract(file_bytes, di_endpoint, di_key), "doc_intel"
        return pages, "pdf"

    # ── Microsoft Office ──────────────────────────────────────────────────────
    if source_type == "docx":
        from .office import extract_docx
        return extract_docx(file_bytes), "docx"

    if source_type == "pptx":
        from .office import extract_pptx
        return extract_pptx(file_bytes), "pptx"

    if source_type == "xlsx":
        from .office import extract_xlsx
        return extract_xlsx(file_bytes), "xlsx"

    # ── Plain text / Markdown / CSV ───────────────────────────────────────────
    if source_type == "txt":
        from .text import extract
        return extract(file_bytes), "txt"

    # ── Image formats (require Document Intelligence) ─────────────────────────
    if source_type == "doc_intel":
        if not di_endpoint or not di_key:
            raise ValueError(
                f"Image files (.{ext}) require Azure Document Intelligence. "
                "Set AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT and "
                "AZURE_DOCUMENT_INTELLIGENCE_KEY in your .env file."
            )
        from .doc_intel import extract
        return extract(file_bytes, di_endpoint, di_key), "doc_intel"

    # Should never reach here — EXTENSION_TO_TYPE is exhaustive above.
    raise ValueError(f"Unhandled source_type '{source_type}' for extension '.{ext}'")
