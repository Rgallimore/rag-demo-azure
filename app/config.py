"""
config.py — Application settings loaded from environment variables or a .env file.

Required settings (must be set for the app to start):
    AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY
    AZURE_SEARCH_ENDPOINT, AZURE_SEARCH_KEY

Optional settings (only required when using the corresponding source type):
    Document Intelligence  → image files and scanned PDFs
    Azure Blob Storage     → /ingest/blob endpoint
    SharePoint / Graph API → /ingest/sharepoint endpoint

See .env.example for the full list with descriptions.
"""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Typed, validated application configuration.

    Values are read from environment variables (case-insensitive) and then
    from the .env file in the working directory.
    """

    # ── Azure OpenAI (required) ───────────────────────────────────────────────
    azure_openai_endpoint: str
    """Base URL of the Azure AI Foundry / Azure OpenAI resource.
    Use the resource root only — do NOT append /api/projects/... paths.
    Format: https://<resource-name>.services.ai.azure.com/"""

    azure_openai_api_key: str
    """API key for Azure OpenAI authentication."""

    azure_openai_api_version: str = "2025-01-01-preview"
    """REST API version. services.ai.azure.com requires 2025-01-01-preview or later."""

    chat_deployment: str = "gpt-4o"
    """Deployment name of the chat model (must match the name in AI Foundry)."""

    embedding_deployment: str = "text-embedding-ada-002"
    """Deployment name of the embedding model. Changing this requires rebuilding
    the search index since vector spaces are model-specific."""

    # ── Azure AI Search (required) ────────────────────────────────────────────
    azure_search_endpoint: str
    """Full URL of the Azure AI Search service.
    Format: https://<service-name>.search.windows.net"""

    azure_search_key: str
    """Admin key for Azure AI Search (read + write). Required for index creation
    and document uploads. A query key is sufficient for chat-only use."""

    search_index_name: str = "rag-documents"
    """Name of the vector index. Created automatically on first ingest."""

    # ── Azure Document Intelligence (optional) ────────────────────────────────
    azure_document_intelligence_endpoint: str | None = None
    """Azure Document Intelligence resource endpoint.
    Required for: image files (JPG, PNG, TIFF, etc.) and scanned PDFs.
    Format: https://<resource-name>.cognitiveservices.azure.com/"""

    azure_document_intelligence_key: str | None = None
    """API key for Azure Document Intelligence."""

    # ── Azure Blob Storage (optional) ─────────────────────────────────────────
    azure_storage_connection_string: str | None = None
    """Azure Storage connection string for the /ingest/blob endpoint.
    Found in: Azure Portal → Storage account → Access keys → Connection string."""

    # ── Microsoft Graph / SharePoint (optional) ───────────────────────────────
    azure_tenant_id: str | None = None
    """Azure AD tenant (directory) ID. Required for SharePoint ingestion."""

    azure_client_id: str | None = None
    """Azure AD application (client) ID. Must have Files.Read.All permission."""

    azure_client_secret: str | None = None
    """Azure AD client secret value from the app registration."""

    model_config = {"env_file": ".env", "case_sensitive": False}


settings = Settings()
