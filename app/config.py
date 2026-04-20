"""
config.py — Application settings loaded from environment variables or a .env file.

All values are validated at startup via pydantic-settings. If a required variable
is missing, the app will raise a clear error before serving any requests.

Environment variables (see .env.example for a template):

    AZURE_OPENAI_ENDPOINT
        The base URL of your Azure AI Foundry resource.
        Format: https://<resource-name>.services.ai.azure.com/
        Found in: AI Foundry → your project → Settings → Azure OpenAI endpoint.
        Do NOT include /api/projects/... — the OpenAI SDK appends its own paths.

    AZURE_OPENAI_API_KEY
        The API key for the Azure OpenAI service attached to your AI Foundry project.
        Found in: Azure Portal → your AI Hub resource → Keys and Endpoint.

    AZURE_OPENAI_API_VERSION
        The REST API version to use for Azure OpenAI calls.
        Must match what your endpoint supports:
          - services.ai.azure.com endpoints require 2025-01-01-preview or later.
          - Classic *.openai.azure.com endpoints support 2024-02-01 (stable GA).

    CHAT_DEPLOYMENT
        The name of the deployed chat model in AI Foundry (e.g. "gpt-4o").
        Must exactly match the deployment name, not the model name.

    EMBEDDING_DEPLOYMENT
        The name of the deployed embedding model (e.g. "text-embedding-ada-002").
        Used to convert text chunks and queries into 1536-dimensional float vectors.

    AZURE_SEARCH_ENDPOINT
        The URL of your Azure AI Search resource.
        Format: https://<service-name>.search.windows.net
        Found in: Azure Portal → AI Search resource → Overview.

    AZURE_SEARCH_KEY
        Admin key for Azure AI Search (gives read/write access to indexes).
        Found in: Azure Portal → AI Search resource → Settings → Keys.

    SEARCH_INDEX_NAME
        Name of the Azure AI Search index that stores document chunks.
        The index is created automatically on the first PDF upload if it doesn't exist.
        Default: "rag-documents"
"""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Typed, validated application configuration.

    Pydantic-settings reads values from environment variables first, then falls
    back to the .env file in the working directory. Variable names are matched
    case-insensitively (e.g. AZURE_OPENAI_ENDPOINT and azure_openai_endpoint
    both map to the same field).
    """

    # ── Azure OpenAI ──────────────────────────────────────────────────────────
    azure_openai_endpoint: str
    """Base URL of the Azure OpenAI / AI Foundry resource (no trailing /api/... path)."""

    azure_openai_api_key: str
    """Secret key used to authenticate requests to Azure OpenAI."""

    azure_openai_api_version: str = "2025-01-01-preview"
    """REST API version. services.ai.azure.com requires 2025-01-01-preview or later."""

    chat_deployment: str = "gpt-4o"
    """Deployment name of the chat completion model used to generate answers."""

    embedding_deployment: str = "text-embedding-ada-002"
    """Deployment name of the embedding model used to vectorise chunks and queries."""

    # ── Azure AI Search ───────────────────────────────────────────────────────
    azure_search_endpoint: str
    """Full URL of the Azure AI Search service (e.g. https://foo.search.windows.net)."""

    azure_search_key: str
    """Admin key for Azure AI Search. Required for index creation and document writes."""

    search_index_name: str = "rag-documents"
    """Name of the vector search index. Created automatically on first upload."""

    model_config = {"env_file": ".env", "case_sensitive": False}


# Single shared instance imported by all other modules.
settings = Settings()
