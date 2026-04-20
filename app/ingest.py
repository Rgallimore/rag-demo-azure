"""
ingest.py — PDF parsing, chunking, embedding, and Azure AI Search indexing pipeline.

End-to-end flow for a single PDF upload
────────────────────────────────────────
1.  Parse    — pypdf extracts plain text from every page of the PDF.
2.  Chunk    — each page's text is split into overlapping character windows.
3.  Embed    — text-embedding-ada-002 converts each chunk into a 1536-dim vector.
4.  Index    — the chunk text + vector + metadata are upserted into Azure AI Search.

Why overlapping chunks?
───────────────────────
A fixed-size sliding window with overlap ensures that sentences or paragraphs
that happen to fall on a chunk boundary are still represented fully in at least
one chunk. Without overlap, a sentence split across two chunks might produce
two weak partial matches instead of one strong one.

    Default: chunk_size=1500 characters, overlap=300 characters.
    A 1500-char chunk is roughly 300–400 tokens, well within the 8192-token
    limit of text-embedding-ada-002 and small enough to stay focused.

Why MD5 for document IDs?
─────────────────────────
Azure AI Search requires a unique string key per document. Using a deterministic
hash of (filename, page_number, chunk_index) means re-uploading the same PDF
will overwrite existing chunks rather than creating duplicates.
"""

import hashlib
import io

from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from openai import AzureOpenAI
from pypdf import PdfReader

from .config import settings
from .search_index import ensure_index


# ── Internal helpers ──────────────────────────────────────────────────────────

def _openai() -> AzureOpenAI:
    """Return a configured Azure OpenAI client.

    A new client is created per call rather than module-level so that settings
    changes (e.g. during testing) are always picked up without restarting.
    """
    return AzureOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version,
    )


def _search() -> SearchClient:
    """Return a SearchClient pointed at the configured index.

    SearchClient is the data-plane client (upload/search/delete documents).
    Index schema management uses SearchIndexClient from search_index.py.
    """
    return SearchClient(
        settings.azure_search_endpoint,
        settings.search_index_name,
        AzureKeyCredential(settings.azure_search_key),
    )


def _chunk(text: str, size: int = 1500, overlap: int = 300) -> list[str]:
    """Split text into overlapping character windows.

    Args:
        text:    The full text to split.
        size:    Maximum character length of each chunk.
        overlap: Number of characters shared between consecutive chunks.
                 Must be less than size, otherwise the window never advances.

    Returns:
        List of non-empty string chunks in document order.

    Example (size=10, overlap=3):
        "Hello world foo" → ["Hello worl", "orld foo"]
        Each chunk starts at: 0, 7, 14, ...  (step = size - overlap = 7)
    """
    chunks, start = [], 0
    while start < len(text):
        chunk = text[start : start + size]
        if chunk.strip():  # skip chunks that are only whitespace
            chunks.append(chunk)
        start += size - overlap
    return chunks


def _embed(client: AzureOpenAI, texts: list[str]) -> list[list[float]]:
    """Convert a batch of text strings into embedding vectors.

    Sends all texts in a single API call to minimise round trips.
    The Azure OpenAI embeddings endpoint accepts up to 2048 inputs per call,
    but we keep batches well below that (limited by chunking logic).

    Args:
        client: An authenticated AzureOpenAI client.
        texts:  Strings to embed. Must be non-empty.

    Returns:
        List of 1536-dimensional float vectors, in the same order as `texts`.
    """
    resp = client.embeddings.create(
        model=settings.embedding_deployment,
        input=texts,
    )
    return [item.embedding for item in resp.data]


# ── Public API ────────────────────────────────────────────────────────────────

def ingest_pdf(file_bytes: bytes, filename: str) -> dict:
    """Parse a PDF, embed every text chunk, and store results in Azure AI Search.

    This is the main entry point called by the /upload HTTP endpoint.
    It runs synchronously; for large PDFs the caller should expect several
    seconds of latency while embeddings are generated page by page.

    Args:
        file_bytes: Raw bytes of the uploaded PDF file.
        filename:   Original filename used as a metadata label and document key.

    Returns:
        A summary dict with keys:
            filename (str)  — echoed back from the argument.
            pages    (int)  — total pages parsed from the PDF.
            chunks   (int)  — total text chunks indexed (pages with no extractable
                              text are skipped and contribute 0 chunks).

    Raises:
        pypdf.errors.PdfReadError:           If the file is not a valid PDF.
        openai.AuthenticationError:          If the OpenAI API key is invalid.
        azure.core.exceptions.HttpResponseError: If the Search upload fails.
    """
    # Ensure the target index exists before we try to upload anything.
    ensure_index()

    reader = PdfReader(io.BytesIO(file_bytes))
    openai_client = _openai()
    search_client = _search()

    docs: list[dict] = []

    for page_num, page in enumerate(reader.pages):
        # extract_text() can return None for image-only or malformed pages.
        text = page.extract_text() or ""
        if not text.strip():
            continue  # Skip blank or image-only pages — nothing to embed.

        chunks = _chunk(text)
        if not chunks:
            continue

        # Embed all chunks from this page in one API call.
        embeddings = _embed(openai_client, chunks)

        for chunk_idx, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            # Deterministic key: re-uploading the same file overwrites old chunks.
            doc_id = hashlib.md5(
                f"{filename}_{page_num}_{chunk_idx}".encode()
            ).hexdigest()

            docs.append(
                {
                    "id": doc_id,
                    "content": chunk,
                    "filename": filename,
                    "page_number": page_num + 1,   # Convert to 1-based for display.
                    "chunk_index": chunk_idx,
                    "content_vector": embedding,
                }
            )

    # Azure AI Search upload_documents accepts up to 1000 docs per call.
    # We stay well under that with batches of 100 to leave headroom for
    # large vector payloads (each 1536-float vector is ~6 KB serialised).
    for i in range(0, len(docs), 100):
        search_client.upload_documents(docs[i : i + 100])

    return {
        "filename": filename,
        "pages": len(reader.pages),
        "chunks": len(docs),
    }


def list_documents() -> list[str]:
    """Return a sorted list of unique filenames currently in the search index.

    Performs a wildcard search and deduplicates filenames client-side.
    Returns an empty list (rather than raising) if the index does not yet
    exist or if the search service is unreachable — this lets the UI render
    an empty state gracefully on a fresh deployment.

    Returns:
        Alphabetically sorted list of PDF filenames that have been ingested.
    """
    try:
        results = _search().search(
            search_text="*",
            select=["filename"],  # Only retrieve the filename field to minimise payload.
            top=1000,             # Upper bound; adjust if expecting more than 1000 docs.
        )
        return sorted({r["filename"] for r in results})
    except Exception:
        return []


def delete_document(filename: str) -> int:
    """Remove all chunks belonging to a given filename from the search index.

    Searches for all chunks with a matching filename field and issues a batch
    delete. This is the only safe way to remove a document — deleting by ID
    would require knowing every chunk ID, which the caller doesn't have.

    Args:
        filename: Exact filename to remove (case-sensitive, must match what
                  was passed to ingest_pdf).

    Returns:
        Number of chunks deleted. Returns 0 if the document was not found.
    """
    client = _search()

    # OData filter syntax requires single quotes to be escaped by doubling them.
    safe = filename.replace("'", "''")

    results = client.search(
        search_text="*",
        filter=f"filename eq '{safe}'",
        select=["id"],   # Only the key field is needed for the delete payload.
        top=1000,
    )

    ids = [{"id": r["id"]} for r in results]
    if ids:
        client.delete_documents(ids)

    return len(ids)
