"""
doc_intel.py — Extract text from images and scanned documents using
               Azure AI Document Intelligence (formerly Form Recognizer).

When to use this extractor
───────────────────────────
  1. Image files (JPG, PNG, TIFF, BMP, WEBP) — these have no text layer at all;
     the only way to extract text is via OCR.

  2. Scanned PDFs — PDFs where each page is a rasterised photograph of a
     physical document. pypdf returns empty strings for these because there
     is no embedded text to extract. The _dispatch.py module automatically
     falls back to this extractor when pypdf produces nothing.

  3. Complex layout documents — documents with multi-column layouts, tables,
     forms, or mixed text/image content where pypdf misorders or drops text.
     Document Intelligence's layout analysis handles these correctly.

Model selection
────────────────
This extractor uses the "prebuilt-read" model, which is optimised purely for
text extraction.  It reads all text on the page in reading order (left-to-right,
top-to-bottom) and returns it with page and line coordinates.

Other available models (not used here, but available if you extend this):
  prebuilt-layout    — extracts text + tables + selection marks. Higher cost.
  prebuilt-document  — extracts text + key-value pairs + tables. Higher cost.
  prebuilt-invoice   — specialised for invoices.
  prebuilt-receipt   — specialised for receipts.
  prebuilt-id-document — specialised for identity documents.

To switch models, change model_id="prebuilt-read" in the begin_analyze_document call.

Azure service limits
─────────────────────
  bytes_source:  max 4 MB per request (enforced by the service).
  URL source:    max 500 MB (not used here — we always use bytes).
  Pages per PDF: up to 2000 pages per call (prebuilt-read).
  Supported PDF page sizes: up to 17 × 17 inches.

For files larger than 4 MB, split the document into smaller chunks before
calling this extractor.  The 4 MB limit applies only when sending bytes;
if you upload the file to Blob Storage first, you can use the URL source path
which supports up to 500 MB.

Latency
────────
Document Intelligence is a remote service.  poller.result() blocks until the
analysis is complete (typically 2–20 seconds depending on page count and
content density).  For large batches, consider calling the async SDK variant
(begin_analyze_document_async) and awaiting concurrently.

Pricing (as of 2025): ~$1.50 per 1000 pages for prebuilt-read.
Compare against text-embedding-ada-002 at $0.0001/1K tokens — DI is the
expensive step for scanned documents.

Dependency: azure-ai-documentintelligence==1.0.0 (in requirements.txt).
"""

from ._base import SourcePage


def extract(file_bytes: bytes, endpoint: str, key: str) -> list[SourcePage]:
    """Analyse a document or image with Azure Document Intelligence prebuilt-read.

    Sends the file bytes synchronously to the service and converts the
    per-page line results into SourcePage objects.

    Args:
        file_bytes: Raw bytes of the document or image to analyse.
                    Must be ≤ 4 MB (Azure service limit for bytes_source).
                    Supported formats: PDF, JPEG, PNG, BMP, TIFF, HEIF.
        endpoint:   Azure Document Intelligence resource endpoint URL.
                    Format: https://<resource-name>.cognitiveservices.azure.com/
                    Found in: Azure Portal → Document Intelligence → Keys and Endpoint.
        key:        Azure Document Intelligence API key (key1 or key2).

    Returns:
        One SourcePage per document page that contains any recognised text.
        Pages with no text (blank pages, pages with only images that DI could
        not read) are skipped and do not appear in the output.
        page_number is taken directly from the Document Intelligence response
        (1-based, reflecting the true page number in the source document).

    Raises:
        azure.core.exceptions.HttpResponseError:
            HTTP 400 — Unsupported file type or malformed bytes.
            HTTP 401 — Invalid API key.
            HTTP 413 — File exceeds 4 MB limit.
            HTTP 429 — Rate limit exceeded (too many concurrent requests).
        azure.core.exceptions.ServiceRequestError:
            Network failure reaching the Document Intelligence endpoint.
    """
    from azure.ai.documentintelligence import DocumentIntelligenceClient
    from azure.ai.documentintelligence.models import AnalyzeDocumentRequest
    from azure.core.credentials import AzureKeyCredential

    client = DocumentIntelligenceClient(
        endpoint=endpoint,
        credential=AzureKeyCredential(key),
    )

    # begin_analyze_document starts a long-running operation on the service.
    # poller.result() blocks the current thread until the operation completes.
    # For async usage, use begin_analyze_document_async and await poller.result().
    poller = client.begin_analyze_document(
        model_id="prebuilt-read",
        body=AnalyzeDocumentRequest(bytes_source=file_bytes),
    )
    result = poller.result()

    pages: list[SourcePage] = []
    for page in result.pages or []:
        # Collect all recognised text lines on this page.
        # line.content is the raw text string; coordinates are not used here
        # (they would be useful for table extraction but not plain text retrieval).
        lines = [line.content for line in (page.lines or []) if line.content]
        text = "\n".join(lines)

        if text.strip():
            # page.page_number is 1-based in the DI response, matching our convention.
            pages.append(SourcePage(text=text, page_number=page.page_number))

    return pages
