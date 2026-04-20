"""
search_index.py — Azure AI Search index definition and lifecycle management.

This module owns everything related to the shape of the search index:
    - Field schema (text fields, vector field, filter fields)
    - HNSW vector search algorithm configuration
    - Idempotent index creation (safe to call on every request)

Index schema
────────────
Each document stored in the index represents one text chunk from a PDF page.

    id              (String, key)   — MD5 hash of filename + page + chunk position.
                                      Deterministic so re-ingesting the same PDF
                                      overwrites existing chunks instead of duplicating.

    content         (String)        — Raw text of the chunk, full-text searchable.

    filename        (String)        — Original PDF filename, filterable and facetable
                                      so documents can be listed and deleted by name.

    page_number     (Int32)         — 1-based page number within the source PDF.
                                      Included in citations shown to the user.

    chunk_index     (Int32)         — 0-based position of this chunk within its page,
                                      useful for debugging ordering issues.

    content_vector  (Collection of  — 1536-dimensional float vector produced by
                     Single)          text-embedding-ada-002. Used for approximate
                                      nearest-neighbour search via HNSW.

Vector search algorithm
───────────────────────
HNSW (Hierarchical Navigable Small World) is an ANN algorithm that builds a
multi-layer graph of vectors. At query time it traverses the graph to find the
approximate k nearest neighbours in sub-linear time — far faster than brute-force
cosine similarity over millions of vectors. Azure AI Search manages the graph
internally; we only need to name the configuration and attach it to the vector field.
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
# This constant must match the model; changing it requires rebuilding the index.
EMBEDDING_DIMENSIONS = 1536


def get_index_client() -> SearchIndexClient:
    """Return an authenticated client for managing index schemas.

    SearchIndexClient is the control-plane client (create/delete/list indexes).
    For document read/write use SearchClient from ingest.py instead.
    """
    return SearchIndexClient(
        settings.azure_search_endpoint,
        AzureKeyCredential(settings.azure_search_key),
    )


def ensure_index() -> None:
    """Create the vector search index if it does not already exist.

    This function is intentionally idempotent — it is called at the start of
    every PDF upload and returns immediately if the index is already present,
    so there is no need to track first-run state separately.

    The index schema is defined here rather than in a JSON file so that it stays
    in sync with the rest of the Python codebase and can reference shared constants
    like EMBEDDING_DIMENSIONS.

    Raises:
        azure.core.exceptions.HttpResponseError: If the Azure AI Search service
            returns an error other than 404 (e.g. auth failure, invalid schema).
    """
    client = get_index_client()

    # Attempt a lightweight GET to check existence before trying to create.
    # ResourceNotFoundError (HTTP 404) is the only expected exception here.
    try:
        client.get_index(settings.search_index_name)
        return  # Index already exists — nothing to do.
    except ResourceNotFoundError:
        pass  # Fall through to creation below.

    # ── Field definitions ─────────────────────────────────────────────────────

    fields = [
        # Primary key — must be unique per document in the index.
        SimpleField(name="id", type=SearchFieldDataType.String, key=True),

        # The raw chunk text. Marked searchable so Azure can also build a
        # traditional inverted index on it (useful for hybrid search later).
        SearchableField(name="content", type=SearchFieldDataType.String),

        # Source PDF filename. filterable=True allows OData $filter queries
        # (used when deleting all chunks belonging to a document).
        # facetable=True enables aggregation counts (used by list_documents).
        SimpleField(
            name="filename",
            type=SearchFieldDataType.String,
            filterable=True,
            facetable=True,
        ),

        # 1-based page number, included in citations returned to the user.
        SimpleField(
            name="page_number",
            type=SearchFieldDataType.Int32,
            filterable=True,
        ),

        # Position of this chunk within the page (0-based). Not queried directly
        # but useful when debugging why a particular chunk was or wasn't retrieved.
        SimpleField(name="chunk_index", type=SearchFieldDataType.Int32),

        # The embedding vector. vector_search_profile_name links this field to
        # the HNSW configuration defined below.
        SearchField(
            name="content_vector",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            vector_search_dimensions=EMBEDDING_DIMENSIONS,
            vector_search_profile_name="vector-profile",
        ),
    ]

    # ── Vector search configuration ───────────────────────────────────────────

    vector_search = VectorSearch(
        # HNSW builds a navigable graph index over the embedding vectors.
        # Default HNSW parameters (m=4, efConstruction=400) are left as-is;
        # they can be tuned here if recall vs. speed trade-offs become relevant.
        algorithms=[HnswAlgorithmConfiguration(name="hnsw-config")],

        # A profile binds an algorithm to a set of fields. The profile name
        # is what the SearchField above references.
        profiles=[
            VectorSearchProfile(
                name="vector-profile",
                algorithm_configuration_name="hnsw-config",
            )
        ],
    )

    # ── Create the index ──────────────────────────────────────────────────────

    index = SearchIndex(
        name=settings.search_index_name,
        fields=fields,
        vector_search=vector_search,
    )
    client.create_index(index)
