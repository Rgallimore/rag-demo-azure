"""
chat.py — Retrieval-Augmented Generation (RAG) chat pipeline.

How RAG works in this module
─────────────────────────────
Traditional LLM chat sends the user's question directly to the model. RAG adds a
retrieval step that pulls relevant document passages first, then injects them into
the prompt as context. This lets the model answer questions about private documents
without fine-tuning.

Step-by-step flow for each user message:

    1. Embed query  — The user's question is converted to a 1536-dim vector using
                      the same text-embedding-ada-002 model used during ingestion.

    2. Vector search — Azure AI Search runs an approximate nearest-neighbour (ANN)
                       query via HNSW, returning the top-k chunks whose embeddings
                       are most similar to the query vector.

    3. Build context — The retrieved chunks are formatted as a numbered list with
                       source citations (filename + page number).

    4. Prompt assembly — The system prompt, prior conversation turns, and a user
                         message containing the context + question are combined.

    5. Streamed response — GPT-4o generates an answer token-by-token. Each token
                           is yielded immediately so the UI can display it in real
                           time without waiting for the full response.

Why temperature=0.1?
────────────────────
RAG answers should be grounded in the retrieved text, not creative. A very low
temperature makes the model more deterministic and less likely to hallucinate
details not present in the context. A small non-zero value (0.1) still allows
natural phrasing variation.

Why rebuild the last user message with context?
───────────────────────────────────────────────
The conversation history sent by the client contains the user's raw question as
the last message. We drop that raw message and replace it with a version that
includes the retrieved context, so GPT-4o always sees the evidence alongside
the question. Prior turns in the history are included as-is to maintain
conversational continuity (e.g. follow-up questions referring to earlier answers).
"""

from typing import Generator

from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery
from openai import AzureOpenAI

from .config import settings

# The system prompt tells the model how to behave and constrains it to the
# provided context. Keeping it concise reduces token usage on every call.
SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using only the document "
    "context provided. If the answer is not in the context, say so clearly. "
    "When referencing information, cite the source document and page number."
)


# ── Internal helpers ──────────────────────────────────────────────────────────

def _openai() -> AzureOpenAI:
    """Return a configured Azure OpenAI client.

    Created per call (not module-level) so that settings changes are always
    reflected without a server restart.
    """
    return AzureOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version,
    )


def _search() -> SearchClient:
    """Return a SearchClient pointed at the configured index.

    Used here for querying; document writes are handled in ingest.py.
    """
    return SearchClient(
        settings.azure_search_endpoint,
        settings.search_index_name,
        AzureKeyCredential(settings.azure_search_key),
    )


def _retrieve(query: str, top_k: int = 5) -> list[dict]:
    """Find the most semantically relevant document chunks for a query.

    Embeds the query string and runs a pure vector search (no keyword matching)
    against the content_vector field in Azure AI Search. The search is
    approximate (HNSW) rather than exact, but recall is typically >95% in
    practice for this index size.

    Args:
        query: The user's natural-language question.
        top_k: Maximum number of chunks to retrieve. Increasing this provides
               more context but also increases the tokens sent to GPT-4o and
               may dilute relevance with weaker matches.

    Returns:
        List of dicts, each with keys: content, filename, page_number.
        Ordered by descending similarity score (best match first).
    """
    openai_client = _openai()

    # Embed the query with the same model used at ingestion time.
    # Mixing embedding models would produce incompatible vector spaces.
    resp = openai_client.embeddings.create(
        model=settings.embedding_deployment,
        input=[query],
    )
    query_vector = resp.data[0].embedding

    # VectorizedQuery wraps the pre-computed vector for submission to Search.
    # k_nearest_neighbors is the number of candidates retrieved from the HNSW
    # graph; top (on the outer search call) then limits the final result set.
    vector_query = VectorizedQuery(
        vector=query_vector,
        k_nearest_neighbors=top_k,
        fields="content_vector",  # Which index field to search against.
    )

    results = _search().search(
        search_text=None,          # Pure vector search — no keyword query.
        vector_queries=[vector_query],
        select=["content", "filename", "page_number"],
        top=top_k,
    )

    return [
        {
            "content": r["content"],
            "filename": r["filename"],
            "page_number": r["page_number"],
        }
        for r in results
    ]


def _build_context(chunks: list[dict]) -> str:
    """Format retrieved chunks into a readable context block for the prompt.

    Each chunk is prefixed with its source citation so GPT-4o can reference
    it in the answer (e.g. "According to report.pdf, page 3, ...").

    Args:
        chunks: List of chunk dicts as returned by _retrieve().

    Returns:
        A single formatted string containing all chunks separated by
        horizontal rules, or a fallback message if no chunks were found.
    """
    if not chunks:
        return "No relevant content found in uploaded documents."

    parts = [
        f"[Source: {c['filename']}, Page {c['page_number']}]\n{c['content']}"
        for c in chunks
    ]
    # Horizontal rule separators help the model distinguish chunk boundaries.
    return "\n\n---\n\n".join(parts)


# ── Public API ────────────────────────────────────────────────────────────────

def stream_chat(history: list[dict], query: str) -> Generator[str, None, None]:
    """Run the full RAG pipeline and stream the GPT-4o response token by token.

    This is a generator — callers iterate over it to receive tokens as they
    arrive from the Azure OpenAI streaming API. The FastAPI endpoint wraps
    this in a Server-Sent Events response so the browser receives tokens
    in real time.

    Args:
        history: Full conversation history in OpenAI message format
                 [{"role": "user"|"assistant", "content": "..."}].
                 The last entry must be the current user message. It will be
                 dropped and replaced with a context-enriched version.
        query:   The current user question (plain text, no context).

    Yields:
        String tokens from the GPT-4o streaming response, in order.
        Callers should concatenate them to reconstruct the full response.

    Raises:
        openai.AuthenticationError:  Bad API key.
        openai.RateLimitError:       Token quota exceeded.
        azure.core.exceptions.HttpResponseError: Azure Search error.
    """
    # Step 1 + 2: Embed the query and retrieve relevant document chunks.
    chunks = _retrieve(query)

    # Step 3: Format the chunks into a readable context block.
    context = _build_context(chunks)

    # Step 4: Build the full prompt message list.
    # The last user message in history is the raw question; we rebuild it with
    # context prepended so the model always has the evidence in front of it.
    context_user_msg = {
        "role": "user",
        "content": f"Context from documents:\n\n{context}\n\n---\n\nQuestion: {query}",
    }

    # Include all prior turns except the last user message (which we replaced above).
    # This preserves follow-up question context without doubling the current query.
    prior = history[:-1] if history else []
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + prior + [context_user_msg]

    # Step 5: Stream the GPT-4o response.
    # temperature=0.1 keeps answers grounded in the retrieved text.
    # max_tokens=1500 caps response length; increase for lengthy summaries.
    stream = _openai().chat.completions.create(
        model=settings.chat_deployment,
        messages=messages,
        stream=True,
        max_tokens=1500,
        temperature=0.1,
    )

    for chunk in stream:
        # Each streaming chunk may or may not contain a content delta.
        # Guard against empty choices (e.g. the final [DONE] chunk).
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content
