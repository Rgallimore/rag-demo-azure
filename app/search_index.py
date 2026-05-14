"""
search_index.py — Azure AI Search index definition and lifecycle management.

UPGRADE NOTE: If you previously ran this app and already have a "rag-documents"
index with the old schema (field named 'filename'), you must delete it before
running again. The index will be recreated automatically on the next upload.
  Azure Portal → your AI Search resource → Indexes → rag-documents → Delete.

Index schema
────────────
Each document stored in the index represents one text chunk from any source.

    id           (String, key)   — MD5 hash of source identifier + page + chunk
                                   position. Deterministic so re-ingesting the
                                   same source overwrites chunks rather than
                                   duplicating them.

    content      (String)        — Raw text of the chunk, full-text searchable.

    source       (String)        — Human-readable identifier for the origin:
                                     PDF/Office/image: original filename
                                     Web:              URL
                                     Database:         user-supplied label
                                     Blob:             "blob:container/path"
                                     SharePoint:       "sharepoint:site/file"
                                   Filterable and facetable for listing and
                                   deleting all chunks from a single source.

    source_type  (String)        — Format/extractor used, one of:
                                     "pdf", "docx", "pptx", "xlsx", "txt",
                                     "web", "database", "blob", "doc_intel"
                                   Filterable; shown alongside citations.

    page_number  (Int32)         — 1-based position within the source:
                                   actual page (PDF/DOCX), slide (PPTX),
                                   section (web), row batch (XLSX/database).

    chunk_index  (Int32)         — 0-based chunk position within its page.
                                   Useful for debugging retrieval ordering.

    content_vector (Collection   — 1536-dimensional float vector from
                    of Single)     text-embedding-ada-002. Used for ANN
                                   search via HNSW.

Vector search algorithm
───────────────────────
HNSW (Hierarchical Navigable Small World) is an approximate nearest-neighbour
graph algorithm. Azure AI Search manages the graph internally; we only specify
the algorithm name and attach it to the vector field via a named profile.
"""

from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import ResourceNotFoundError
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    HnswAlgorithmConfiguration,
    SearchField,
    SearchFieldDataType,
    SearchIndex,
    SearchableField,
    SimpleField,
    VectorSearch,
    VectorSearchProfile,
)

from .config import settings

# text-embedding-ada-002 always produces 1536-dimensional vectors.
# Changing the embedding model requires rebuilding the index with a new dimension.
EMBEDDING_DIMENSIONS = 1536


def get_index_client() -> SearchIndexClient:
    """Return an authenticated client for managing index schemas (control plane)."""
    return SearchIndexClient(
        settings.azure_search_endpoint,
        AzureKeyCredential(settings.azure_search_key),
    )


def ensure_index() -> None:
    """Create the vector search index if it does not already exist.

    Idempotent — safe to call on every ingest request. Returns immediately
    if the index is already present. Only creates; never modifies an existing
    index (schema changes require manual deletion and recreation).

    Raises:
        azure.core.exceptions.HttpResponseError: On auth failures or invalid schema.
    """
    client = get_index_client()
    try:
        client.get_index(settings.search_index_name)
        return  # Already exists.
    except ResourceNotFoundError:
        pass

    fields = [
        SimpleField(name="id", type=SearchFieldDataType.String, key=True),

        SearchableField(name="content", type=SearchFieldDataType.String),

        # source: the origin identifier (filename, URL, blob path, etc.)
        # filterable=True  → OData $filter for delete-by-source
        # facetable=True   → aggregation for list_documents()
        SimpleField(
            name="source",
            type=SearchFieldDataType.String,
            filterable=True,
            facetable=True,
        ),

        # source_type: content format ("pdf", "web", "database", etc.)
        SimpleField(
            name="source_type",
            type=SearchFieldDataType.String,
            filterable=True,
        ),

        SimpleField(
            name="page_number",
            type=SearchFieldDataType.Int32,
            filterable=True,
        ),

        SimpleField(name="chunk_index", type=SearchFieldDataType.Int32),

        # allowed_roles: list of role strings that may retrieve this chunk.
        # e.g. ["public"] or ["admin", "hr"]
        # Filtered at query time via OData any() so restricted chunks are
        # never returned to unauthorised callers.
        SimpleField(
            name="allowed_roles",
            type=SearchFieldDataType.Collection(SearchFieldDataType.String),
            filterable=True,
        ),

        SearchField(
            name="content_vector",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            vector_search_dimensions=EMBEDDING_DIMENSIONS,
            vector_search_profile_name="vector-profile",
        ),
    ]

    vector_search = VectorSearch(
        algorithms=[HnswAlgorithmConfiguration(name="hnsw-config")],
        profiles=[
            VectorSearchProfile(
                name="vector-profile",
                algorithm_configuration_name="hnsw-config",
            )
        ],
    )

    client.create_index(
        SearchIndex(
            name=settings.search_index_name,
            fields=fields,
            vector_search=vector_search,
        )
    )
