"""
ingest.py — Source-agnostic ingestion pipeline + one public function per source type.

Architecture
────────────
All source types share the same core pipeline:
    1. Extract  — source-specific extractor produces list[SourcePage]
    2. Chunk    — each page split into overlapping character windows
    3. Embed    — text-embedding-ada-002 converts chunks to 1536-dim vectors
    4. Index    — chunks upserted into Azure AI Search

The source-specific logic lives entirely in app/extractors/. Once a list of
SourcePage objects exists, _ingest_core() handles the rest identically for
every source type.

Public API (called by main.py)
──────────────────────────────
    ingest_file(file_bytes, filename)                    → PDF, DOCX, PPTX, XLSX, TXT, images
    ingest_url(url)                                      → web page
    ingest_database(connection_string, query, label)     → SQL query results
    ingest_blob(container, blob_path)                    → Azure Blob Storage
    ingest_sharepoint(site_url, file_path)               → SharePoint / OneDrive
    list_documents()                                     → list ingested sources
    delete_document(source)                              → remove a source from the index
"""

import hashlib

from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from openai import AzureOpenAI

from .config import settings
from .extractors import SourcePage, dispatch_bytes
from .search_index import ensure_index


# ── Internal helpers ──────────────────────────────────────────────────────────

def _openai() -> AzureOpenAI:
    """Return a configured Azure OpenAI client."""
    return AzureOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version,
    )


def _search() -> SearchClient:
    """Return a SearchClient pointed at the configured index (data plane)."""
    return SearchClient(
        settings.azure_search_endpoint,
        settings.search_index_name,
        AzureKeyCredential(settings.azure_search_key),
    )


def _chunk(text: str, size: int = 1500, overlap: int = 300) -> list[str]:
    """Split text into overlapping character windows.

    Overlap ensures sentences that fall on a chunk boundary are fully
    represented in at least one chunk. step = size - overlap.
    """
    chunks, start = [], 0
    while start < len(text):
        chunk = text[start : start + size]
        if chunk.strip():
            chunks.append(chunk)
        start += size - overlap
    return chunks


def _embed(client: AzureOpenAI, texts: list[str]) -> list[list[float]]:
    """Convert a batch of strings to embedding vectors in one API call."""
    resp = client.embeddings.create(
        model=settings.embedding_deployment,
        input=texts,
    )
    return [item.embedding for item in resp.data]


def _ingest_core(
    pages: list[SourcePage],
    source: str,
    source_type: str,
    allowed_roles: list[str] | None = None,
) -> dict:
    """Chunk, embed, and index a list of SourcePages from any origin.

    This is the single pipeline shared by all source types. The caller is
    responsible for extracting SourcePages; this function takes over from there.

    Args:
        pages:       Text pages produced by any extractor.
        source:        Human-readable source identifier stored in the index
                       (filename, URL, blob path, etc.).
        source_type:   Format label stored in the index ("pdf", "web", etc.).
        allowed_roles: Roles permitted to retrieve chunks from this source.
                       Defaults to ["public"] when omitted.

    Returns:
        Summary dict: source (str), source_type (str), pages (int), chunks (int).
    """
    ensure_index()
    roles = allowed_roles if allowed_roles else ["public"]

    openai_client = _openai()
    search_client = _search()
    docs: list[dict] = []

    for page in pages:
        if not page.text.strip():
            continue

        chunks = _chunk(page.text)
        if not chunks:
            continue

        embeddings = _embed(openai_client, chunks)

        for chunk_idx, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            # Deterministic ID: re-ingesting the same source overwrites existing chunks.
            doc_id = hashlib.md5(
                f"{source}_{page.page_number}_{chunk_idx}".encode()
            ).hexdigest()
            docs.append(
                {
                    "id": doc_id,
                    "content": chunk,
                    "source": source,
                    "source_type": source_type,
                    "page_number": page.page_number,
                    "chunk_index": chunk_idx,
                    "content_vector": embedding,
                    "allowed_roles": roles,
                }
            )

    # Azure AI Search upload_documents accepts up to 1000 docs per call.
    # Batches of 100 leave headroom for large vector payloads (~6 KB each).
    for i in range(0, len(docs), 100):
        search_client.upload_documents(docs[i : i + 100])

    return {
        "source": source,
        "source_type": source_type,
        "pages": len(pages),
        "chunks": len(docs),
    }


# ── Public ingestion functions ────────────────────────────────────────────────

def ingest_file(file_bytes: bytes, filename: str, allowed_roles: list[str] | None = None) -> dict:
    """Ingest any supported file format: PDF, DOCX, PPTX, XLSX, TXT, MD, or images.

    Dispatches to the correct extractor based on file extension. Scanned PDFs
    with no text layer automatically fall back to Azure Document Intelligence
    if AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT and _KEY are configured.

    Args:
        file_bytes: Raw bytes of the uploaded file.
        filename:   Original filename (used for type detection and as the
                    source identifier stored in the index).

    Returns:
        Ingestion summary: source, source_type, pages, chunks.

    Raises:
        ValueError: If the file extension is unsupported.
    """
    pages, source_type = dispatch_bytes(
        file_bytes,
        filename,
        di_endpoint=settings.azure_document_intelligence_endpoint,
        di_key=settings.azure_document_intelligence_key,
    )
    return _ingest_core(pages, source=filename, source_type=source_type, allowed_roles=allowed_roles)


def ingest_url(url: str, allowed_roles: list[str] | None = None) -> dict:
    """Scrape a web page and ingest its text content.

    The page is split into sections by top-level headings. Non-content
    elements (nav, footer, scripts) are stripped before indexing.

    Args:
        url: HTTP/HTTPS URL to fetch and ingest.

    Returns:
        Ingestion summary: source (the URL), source_type ("web"), pages, chunks.
    """
    from .extractors.web import extract

    pages = extract(url)
    return _ingest_core(pages, source=url, source_type="web", allowed_roles=allowed_roles)


def ingest_database(connection_string: str, query: str, label: str, allowed_roles: list[str] | None = None) -> dict:
    """Run a SQL SELECT query and ingest the result rows.

    Rows are formatted as "column: value" pairs and batched into pages.
    The label is stored as the source identifier in the index — use something
    descriptive like "postgres:sales_db/customers" or "monthly_report_rows".

    Args:
        connection_string: SQLAlchemy database URL.
        query:             SQL SELECT statement to execute.
        label:             Human-readable name for this data source.

    Returns:
        Ingestion summary: source (the label), source_type ("database"), pages, chunks.
    """
    from .extractors.database import extract

    pages = extract(connection_string, query)
    return _ingest_core(pages, source=label, source_type="database", allowed_roles=allowed_roles)


def ingest_blob(container: str, blob_path: str, allowed_roles: list[str] | None = None) -> dict:
    """Download a file from Azure Blob Storage and ingest it.

    The Azure Storage connection string is read from settings
    (AZURE_STORAGE_CONNECTION_STRING); it is not accepted in the request body.

    Args:
        container: Blob Storage container name.
        blob_path: Full path to the blob (e.g. "reports/annual.pdf").

    Returns:
        Ingestion summary: source ("blob:container/path"), source_type, pages, chunks.

    Raises:
        RuntimeError: If AZURE_STORAGE_CONNECTION_STRING is not configured.
    """
    if not settings.azure_storage_connection_string:
        raise RuntimeError(
            "Blob ingestion requires AZURE_STORAGE_CONNECTION_STRING in .env"
        )

    from .extractors.blob import extract

    pages, source_type = extract(
        container=container,
        blob_path=blob_path,
        connection_string=settings.azure_storage_connection_string,
        di_endpoint=settings.azure_document_intelligence_endpoint,
        di_key=settings.azure_document_intelligence_key,
    )
    source = f"blob:{container}/{blob_path}"
    return _ingest_core(pages, source=source, source_type=source_type, allowed_roles=allowed_roles)


def ingest_sharepoint(site_url: str, file_path: str, allowed_roles: list[str] | None = None) -> dict:
    """Download a file from SharePoint / OneDrive and ingest it.

    Credentials are read from settings (AZURE_TENANT_ID, AZURE_CLIENT_ID,
    AZURE_CLIENT_SECRET); they are not accepted in the request body.

    Args:
        site_url:  Full SharePoint site URL
                   (e.g. https://contoso.sharepoint.com/sites/MyTeam).
        file_path: Server-relative path within the Documents library
                   (e.g. /Shared Documents/Reports/Q4.pdf).

    Returns:
        Ingestion summary: source ("sharepoint:site_url/file_path"), source_type, pages, chunks.

    Raises:
        RuntimeError: If SharePoint credentials are not configured.
    """
    if not all(
        [
            settings.azure_tenant_id,
            settings.azure_client_id,
            settings.azure_client_secret,
        ]
    ):
        raise RuntimeError(
            "SharePoint ingestion requires AZURE_TENANT_ID, AZURE_CLIENT_ID, "
            "and AZURE_CLIENT_SECRET in .env"
        )

    from .extractors.sharepoint import extract

    pages, source_type = extract(
        site_url=site_url,
        file_path=file_path,
        tenant_id=settings.azure_tenant_id,
        client_id=settings.azure_client_id,
        client_secret=settings.azure_client_secret,
        di_endpoint=settings.azure_document_intelligence_endpoint,
        di_key=settings.azure_document_intelligence_key,
    )
    source = f"sharepoint:{site_url}{file_path}"
    return _ingest_core(pages, source=source, source_type=source_type, allowed_roles=allowed_roles)


# ── Index query helpers ───────────────────────────────────────────────────────

def list_documents() -> list[dict]:
    """Return metadata for all distinct sources currently in the index.

    Returns:
        Sorted list of dicts with keys: source (str), source_type (str).
        Returns [] if the index doesn't exist yet or the search service
        is unreachable (allows the UI to render an empty state gracefully).
    """
    try:
        results = _search().search(
            search_text="*",
            select=["source", "source_type"],
            top=1000,
        )
        seen: dict[str, str] = {}
        for r in results:
            if r["source"] not in seen:
                seen[r["source"]] = r.get("source_type", "unknown")
        return [
            {"source": s, "source_type": t} for s, t in sorted(seen.items())
        ]
    except Exception:
        return []


def delete_document(source: str) -> int:
    """Remove all index chunks belonging to the given source identifier.

    Args:
        source: Exact source string as returned by list_documents()
                (e.g. "report.pdf", "https://...", "blob:container/path").

    Returns:
        Number of chunks deleted. 0 means the source was not found.
    """
    client = _search()
    safe = source.replace("'", "''")  # Escape single quotes for OData filter.
    results = client.search(
        search_text="*",
        filter=f"source eq '{safe}'",
        select=["id"],
        top=1000,
    )
    ids = [{"id": r["id"]} for r in results]
    if ids:
        client.delete_documents(ids)
    return len(ids)
