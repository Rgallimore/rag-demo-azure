"""
office.py — Extract text from Microsoft Office formats: DOCX, PPTX, XLSX.

Each format has a distinct internal structure, so each gets its own extractor
function. All three follow the same output contract: return list[SourcePage]
where each page represents a logically coherent unit of text.

DOCX — Word documents
──────────────────────
Word documents are made up of paragraphs, each of which has a style name.
Paragraphs styled "Heading 1" are treated as section boundaries — the document
is split at each Heading 1, and each section becomes one SourcePage.

Why split by Heading 1?
  Feeding the entire document as a single chunk would exceed the embedding
  model's token limit for long documents, and would produce one massive vector
  that matches poorly against specific queries. Splitting by top-level heading
  creates focused sections that are more likely to match targeted questions.

Fallback for documents without headings:
  If no Heading 1 paragraphs are found, all paragraphs are collected into a
  single SourcePage. The ingest chunker (_chunk() in ingest.py) will then
  split it by character count if it is too long.

PPTX — PowerPoint presentations
─────────────────────────────────
Each slide is treated as one SourcePage. Text is extracted from all shapes on
the slide — titles, body text boxes, table cells, and notes are all included.
Slides with no text content are skipped.

Why one page per slide?
  Slides are self-contained units of information. Merging slides would mix
  unrelated topics; splitting a slide would fragment its context. Slide-level
  granularity gives the retriever the right unit to return.

XLSX — Excel spreadsheets
──────────────────────────
Spreadsheets contain tabular data with no natural "page" boundary. Rows are
formatted as "ColumnName: value | ColumnName: value" strings (one per row),
then grouped into batches of ROWS_PER_BATCH to keep each SourcePage at a
reasonable token count.

Row formatting strategy:
  - The first non-empty row is used as column headers.
  - NULL/None cells are omitted entirely to avoid "Column: None" noise.
  - Each batch is prefixed with "Sheet: <name>" so the citation in the chat
    response identifies which worksheet was retrieved.

Why ROWS_PER_BATCH = 50?
  50 rows at ~80 chars/row ≈ 4000 chars ≈ 1000 tokens, well within
  text-embedding-ada-002's 8192-token limit. Larger batches improve
  the chance of retrieving adjacent rows together, but reduce precision.
  Tune this constant up or down based on your data's row width.

Dependencies: python-docx, python-pptx, openpyxl (all in requirements.txt).
"""

import io

from ._base import SourcePage

# Rows per SourcePage for Excel data. See module docstring for rationale.
ROWS_PER_BATCH = 50


def extract_docx(file_bytes: bytes) -> list[SourcePage]:
    """Extract text from a Word .docx file, split by top-level headings.

    Iterates over every paragraph in document order. When a paragraph with
    style "Heading 1" is encountered, the current accumulated text is flushed
    as a new SourcePage and a fresh section begins.

    Args:
        file_bytes: Raw .docx file content.

    Returns:
        List of SourcePage objects, one per Heading 1 section. If the document
        has no Heading 1 paragraphs, returns a single SourcePage containing
        all paragraph text joined by newlines.
        Returns an empty list if the document has no text at all.

    Notes:
        - Tables, headers, footers, and text boxes are NOT extracted by
          python-docx's paragraph iteration. Use Azure Document Intelligence
          for documents where those elements carry important content.
        - Sub-headings (Heading 2, Heading 3) are treated as ordinary text
          and included in the body of the surrounding Heading 1 section.
    """
    from docx import Document

    doc = Document(io.BytesIO(file_bytes))
    pages: list[SourcePage] = []
    current_lines: list[str] = []
    page_num = 1

    for para in doc.paragraphs:
        is_heading1 = para.style.name.startswith("Heading 1")

        # When a new top-level heading is encountered, flush the previous section.
        # We check current_lines to avoid creating empty pages at the document start.
        if is_heading1 and current_lines:
            pages.append(
                SourcePage(text="\n".join(current_lines), page_number=page_num)
            )
            current_lines = []
            page_num += 1

        # Append non-empty paragraph text (headings and body alike).
        if para.text.strip():
            current_lines.append(para.text)

    # Flush the final section (no heading follows it to trigger the flush above).
    if current_lines:
        pages.append(SourcePage(text="\n".join(current_lines), page_number=page_num))

    return pages


def extract_pptx(file_bytes: bytes) -> list[SourcePage]:
    """Extract text from a PowerPoint .pptx file, one SourcePage per slide.

    Iterates over all slides and collects text from every shape that has a
    text attribute. Multiple text blocks on the same slide are joined with
    double newlines to preserve visual separation.

    Args:
        file_bytes: Raw .pptx file content.

    Returns:
        List of SourcePage objects, one per slide that contains any text.
        Slides with no text shapes (e.g. image-only or blank slides) are
        skipped and do not appear in the output.
        Slide numbering is 1-based and reflects original slide order, so
        citations accurately reference the correct slide.
    """
    from pptx import Presentation

    prs = Presentation(io.BytesIO(file_bytes))
    pages: list[SourcePage] = []

    for slide_num, slide in enumerate(prs.slides, start=1):
        texts: list[str] = []

        for shape in slide.shapes:
            # Not all shapes have text — only those with a text_frame attribute do.
            # Checking hasattr avoids exceptions on image, chart, and table shapes
            # that don't implement the text property.
            if hasattr(shape, "text") and shape.text.strip():
                texts.append(shape.text.strip())

        if texts:
            pages.append(
                SourcePage(text="\n\n".join(texts), page_number=slide_num)
            )

    return pages


def extract_xlsx(file_bytes: bytes) -> list[SourcePage]:
    """Extract tabular data from an Excel .xlsx file, batched by worksheet.

    Processes each worksheet independently. Rows are formatted as key-value
    strings and grouped into fixed-size batches to keep each SourcePage at a
    reasonable token count for the embedding model.

    Args:
        file_bytes: Raw .xlsx file content.

    Returns:
        List of SourcePage objects, one per row batch per worksheet.
        Worksheets with no data rows (only headers, or fully empty) produce
        no SourcePages and are silently skipped.
        page_number resets to 1 for each worksheet to keep numbers meaningful
        within a sheet context.

    Notes:
        - read_only=True and data_only=True are set for performance.
          data_only=True returns computed cell values rather than formulas,
          which is what we want for text extraction.
        - Completely empty rows are skipped to avoid padding the index with
          blank entries.
        - Cells containing None are excluded from the formatted row string,
          so sparse sheets (many empty cells) produce compact output.
    """
    import openpyxl

    wb = openpyxl.load_workbook(
        io.BytesIO(file_bytes),
        read_only=True,   # Faster for large files; cannot modify the workbook.
        data_only=True,   # Return evaluated cell values, not formula strings.
    )
    pages: list[SourcePage] = []

    for sheet in wb.worksheets:
        headers: list[str] | None = None
        formatted_rows: list[str] = []

        for row in sheet.iter_rows(values_only=True):
            # Skip rows where every cell is None (blank rows between data sections).
            if not any(cell is not None for cell in row):
                continue

            # The first non-empty row is treated as the header row.
            # Column names are used in the "col: value" formatting below.
            if headers is None:
                headers = [
                    str(cell) if cell is not None else f"col{i}"
                    for i, cell in enumerate(row)
                ]
                continue

            # Format each data row as "col: value | col: value".
            # None cells are omitted; extra columns beyond header count are ignored.
            parts = [
                f"{headers[i]}: {cell}"
                for i, cell in enumerate(row)
                if cell is not None and i < len(headers)
            ]
            if parts:
                formatted_rows.append(" | ".join(parts))

        if not formatted_rows:
            continue  # Skip worksheets with no data rows.

        # Group rows into fixed-size batches.
        # The sheet name is prepended to each batch so the citation
        # "Sheet: SalesData, Page 2" tells the user exactly where to look.
        for batch_num, start in enumerate(
            range(0, len(formatted_rows), ROWS_PER_BATCH), start=1
        ):
            batch_text = (
                f"Sheet: {sheet.title}\n\n"
                + "\n".join(formatted_rows[start : start + ROWS_PER_BATCH])
            )
            pages.append(SourcePage(text=batch_text, page_number=batch_num))

    wb.close()
    return pages
