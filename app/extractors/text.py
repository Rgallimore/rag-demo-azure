"""
text.py — Extract text from plain-text files: TXT, Markdown, CSV.

Plain-text files have no internal page structure, so the entire file is
returned as a single SourcePage. The ingest chunker in ingest.py will split
it into overlapping windows of appropriate size.

CSV files are decoded as plain text rather than parsed into rows. This keeps
the extractor dependency-free and lets the chunker handle long CSVs naturally.
If structured row-level retrieval is needed for CSV data, use the database
extractor with a SQLite or DuckDB connection string instead.
"""

from ._base import SourcePage

# Encodings to try in order when decoding the file bytes.
# UTF-8 covers most modern files; latin-1 is a lossless fallback for legacy text.
_ENCODINGS = ("utf-8", "utf-8-sig", "latin-1")


def extract(file_bytes: bytes) -> list[SourcePage]:
    """Decode a plain-text file and return it as a single SourcePage.

    Args:
        file_bytes: Raw file content (TXT, MD, Markdown, or CSV).

    Returns:
        A single-element list containing the full file text as page 1.
        Returns an empty list if the file contains no printable text.
    """
    text = _decode(file_bytes)
    if not text.strip():
        return []
    return [SourcePage(text=text, page_number=1)]


def _decode(file_bytes: bytes) -> str:
    """Attempt to decode bytes using a sequence of encodings.

    Tries each encoding in _ENCODINGS and returns on the first success.
    Falls back to latin-1 with replacement characters if all else fails
    (latin-1 can decode any byte sequence without raising an exception).
    """
    for encoding in _ENCODINGS:
        try:
            return file_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    # Should never reach here since latin-1 never raises, but just in case:
    return file_bytes.decode("latin-1", errors="replace")
