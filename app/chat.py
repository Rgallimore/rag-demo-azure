"""
chat.py — Retrieval-Augmented Generation (RAG) chat pipeline.

Unchanged from the single-source version except that citations now show
source_type alongside the source identifier, so users can tell at a glance
whether the answer came from a PDF, a web page, a database query, etc.

Full RAG flow per message
──────────────────────────
    1. Embed query   — query → 1536-dim vector via text-embedding-ada-002
    2. Vector search — HNSW ANN search over content_vector in Azure AI Search
    3. Build context — retrieved chunks formatted with source citations
    4. Assemble prompt — system prompt + conversation history + context+question
    5. Stream response — GPT-4o yields tokens; caller yields them to the client

Citation format in the context block:
    [Source: report.pdf (pdf), Page 3]
    [Source: https://example.com (web), Page 1]
    [Source: blob:mycontainer/data.xlsx (xlsx), Page 2]
"""

from typing import Generator

from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery
from openai import AzureOpenAI

from .config import settings

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using only the document "
    "context provided. If the answer is not in the context, say so clearly. "
    "When referencing information, cite the source and page number shown in the context."
)


def _openai() -> AzureOpenAI:
    return AzureOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version,
    )


def _search() -> SearchClient:
    return SearchClient(
        settings.azure_search_endpoint,
        settings.search_index_name,
        AzureKeyCredential(settings.azure_search_key),
    )


def _retrieve(query: str, top_k: int = 5) -> list[dict]:
    """Embed the query and run a vector search to find the most relevant chunks.

    Args:
        query: User's natural-language question.
        top_k: Number of chunks to retrieve.

    Returns:
        List of dicts with keys: content, source, source_type, page_number.
        Ordered by descending similarity score (best match first).
    """
    openai_client = _openai()
    resp = openai_client.embeddings.create(
        model=settings.embedding_deployment,
        input=[query],
    )
    query_vector = resp.data[0].embedding

    results = _search().search(
        search_text=None,
        vector_queries=[
            VectorizedQuery(
                vector=query_vector,
                k_nearest_neighbors=top_k,
                fields="content_vector",
            )
        ],
        select=["content", "source", "source_type", "page_number"],
        top=top_k,
    )

    return [
        {
            "content":     r["content"],
            "source":      r["source"],
            "source_type": r.get("source_type", "unknown"),
            "page_number": r["page_number"],
        }
        for r in results
    ]


def _build_context(chunks: list[dict]) -> str:
    """Format retrieved chunks into a labelled context block for the prompt.

    Each chunk is prefixed with its source citation so GPT-4o can reference
    it accurately. source_type is included so the model can frame answers
    appropriately (e.g. "according to the web page…" vs "on page 3 of…").
    """
    if not chunks:
        return "No relevant content found in the indexed sources."

    parts = [
        f"[Source: {c['source']} ({c['source_type']}), Page {c['page_number']}]\n{c['content']}"
        for c in chunks
    ]
    return "\n\n---\n\n".join(parts)


def stream_chat(history: list[dict], query: str) -> Generator[str, None, None]:
    """Run the full RAG pipeline and stream GPT-4o's response token by token.

    Args:
        history: Full conversation history in OpenAI message format.
                 The last entry must be the current user message — it is
                 replaced with a context-enriched version before calling GPT-4o.
        query:   The current user question as plain text.

    Yields:
        String tokens from the GPT-4o streaming response, in order.
    """
    chunks = _retrieve(query)
    context = _build_context(chunks)

    # Rebuild the last user message with retrieved context prepended.
    # Prior turns are kept as-is for conversational continuity.
    prior = history[:-1] if history else []
    messages = (
        [{"role": "system", "content": SYSTEM_PROMPT}]
        + prior
        + [
            {
                "role": "user",
                "content": (
                    f"Context from sources:\n\n{context}\n\n---\n\nQuestion: {query}"
                ),
            }
        ]
    )

    stream = _openai().chat.completions.create(
        model=settings.chat_deployment,
        messages=messages,
        stream=True,
        max_tokens=1500,
        temperature=0.1,
    )

    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content
