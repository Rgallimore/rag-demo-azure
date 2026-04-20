"""
_base.py — Shared data structures for all source extractors.

Design principle
────────────────
Every extractor in this package — regardless of whether it reads a PDF, scrapes
a web page, or queries a database — returns a list[SourcePage].  This uniform
return type is the contract that lets ingest.py's _ingest_core() pipeline treat
all sources identically: once you have SourcePage objects, they are chunked,
embedded, and indexed the same way no matter where the text came from.

The SourcePage type is intentionally minimal. It carries only what the ingest
pipeline needs:
  - text:        the raw content to embed and index.
  - page_number: a 1-based position label stored in the index and shown in
                 citations returned to the user ("Page 3 of report.pdf").

No extractor-specific metadata (e.g. slide title, sheet name, HTTP headers) is
stored on SourcePage itself.  Such information can be prepended to the text
field by the extractor — for example, office.py prepends "Sheet: SalesData\n\n"
before the row data so that context is available to the language model without
requiring extra index fields.
"""

from dataclasses import dataclass


@dataclass
class SourcePage:
    """A single unit of extracted text from any source type.

    Attributes:
        text:
            The raw text content to be chunked, embedded, and stored.
            Should be plain text — HTML tags, markdown syntax, and binary
            data should be stripped by the extractor before creating this object.
            Empty or whitespace-only text is silently skipped by _ingest_core().

        page_number:
            A 1-based integer identifier for this unit within its source.
            The meaning varies by source type, but is always 1-based:

            PDF / DOCX / Doc Intelligence:
                Actual page number within the document.
            PPTX:
                Slide number (1 = first slide).
            XLSX:
                Row-batch number within a worksheet (1 = first batch of
                ROWS_PER_BATCH rows). Resets to 1 for each worksheet.
            Web page:
                Section number — the page is split by <h1>/<h2> headings
                and each section is numbered in document order.
                Pages with no headings use 1.
            Plain text / Markdown / CSV:
                Always 1 — the entire file is one SourcePage.
            Database:
                Row-batch number across the full query result set.
            Blob / SharePoint:
                Inherits from whichever format extractor handles the
                downloaded file (same rules as PDF, DOCX, etc.).

            This value is stored in the index and shown to users in citations
            like "[Source: report.pdf (pdf), Page 3]".  For sources where
            "page" is approximate (e.g. web sections, DB batches), it still
            provides a useful reference point for tracing back to the original.
    """

    text: str
    page_number: int
