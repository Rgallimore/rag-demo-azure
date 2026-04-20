"""
main.py — FastAPI application entry point and HTTP route definitions.

This module wires together the ingestion and chat pipelines into a set of
HTTP endpoints consumed by the single-page web UI in static/index.html.

Routes
──────
    GET  /                          Serve the chat UI (index.html).
    POST /upload                    Upload a PDF and run the ingestion pipeline.
    GET  /documents                 List filenames of all ingested documents.
    DELETE /documents/{filename}    Remove all chunks for a document from the index.
    POST /chat                      Run the RAG pipeline and stream the response.

Streaming
─────────
The /chat endpoint returns a Server-Sent Events (SSE) stream rather than a
single JSON response. Each event carries one token from the GPT-4o streaming
API, allowing the browser to render text incrementally as it arrives.

SSE frame format used here:
    data: {"token": "Hello"}\n\n   — a content token
    data: {"error": "..."}\n\n     — an error mid-stream
    data: [DONE]\n\n               — signals end of stream

The frontend reads these frames via the Fetch Streams API (not EventSource,
which only supports GET requests).

CORS
────
CORS is wide-open (allow_origins=["*"]) for local development convenience.
In production, restrict this to your actual frontend domain.
"""

import json
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .chat import stream_chat
from .ingest import delete_document, ingest_pdf, list_documents

app = FastAPI(
    title="RAG Chatbot",
    description="Retrieval-Augmented Generation chatbot powered by Azure AI Foundry and Azure AI Search.",
)

# Allow all origins in development. Restrict to specific domains in production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Resolve the static directory relative to this file so the app works regardless
# of where uvicorn is launched from.
_static = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(_static)), name="static")


class ChatRequest(BaseModel):
    """Request body for the /chat endpoint.

    Attributes:
        messages: Full conversation history in OpenAI message format.
                  Each entry must have "role" ("user" or "assistant") and
                  "content" (string). The last entry should be the current
                  user question; the RAG pipeline replaces it with a
                  context-enriched version before calling GPT-4o.
        query:    The current user question as plain text. Sent separately
                  from messages so the server can embed it for vector search
                  without parsing the history.
    """

    messages: list[dict]
    query: str


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def root():
    """Serve the single-page chat UI.

    The HTML file is read from disk on each request so edits to index.html
    take effect without restarting the server (useful during development).
    """
    return (_static / "index.html").read_text(encoding="utf-8")


@app.post(
    "/upload",
    summary="Upload and ingest a PDF",
    response_description="Ingestion summary with page and chunk counts.",
)
async def upload(file: UploadFile = File(...)):
    """Accept a PDF file upload, parse it, embed every text chunk, and index it.

    The file is read entirely into memory before processing. For very large PDFs
    (hundreds of pages) this endpoint may take 30–60 seconds due to the number
    of embedding API calls. A 50 MB file size limit is enforced as a safety guard.

    Args:
        file: Multipart file upload. Must have a .pdf extension.

    Returns:
        JSON with keys: filename (str), pages (int), chunks (int).

    Raises:
        400 if the file is not a PDF or exceeds 50 MB.
        500 if the Azure OpenAI or Search service returns an error.
    """
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    contents = await file.read()

    if len(contents) > 50 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large (max 50 MB).")

    try:
        result = ingest_pdf(contents, file.filename)
    except Exception as e:
        # Surface the underlying error message so the UI can display it.
        raise HTTPException(status_code=500, detail=str(e))

    return result


@app.get(
    "/documents",
    summary="List ingested documents",
    response_description="Sorted list of ingested PDF filenames.",
)
async def get_documents():
    """Return the unique filenames of all documents currently in the search index.

    Returns an empty list if no documents have been uploaded yet or if the
    index does not exist (graceful empty state on a fresh deployment).

    Returns:
        JSON: {"documents": ["file1.pdf", "file2.pdf", ...]}
    """
    return {"documents": list_documents()}


@app.delete(
    "/documents/{filename:path}",
    summary="Remove a document from the index",
    response_description="Number of chunks deleted and the filename.",
)
async def remove_document(filename: str):
    """Delete all index chunks associated with a given filename.

    The {filename:path} path parameter type allows filenames that contain
    slashes (e.g. if the original PDF had a path-like name).

    Args:
        filename: Exact filename to remove, as returned by GET /documents.

    Returns:
        JSON: {"deleted": <int>, "filename": "<str>"}
        deleted=0 means the document was not found (not an error).
    """
    count = delete_document(filename)
    return {"deleted": count, "filename": filename}


@app.post(
    "/chat",
    summary="Ask a question (streaming)",
    response_description="Server-Sent Events stream of GPT-4o tokens.",
)
async def chat(request: ChatRequest):
    """Run the RAG pipeline and stream GPT-4o's response as Server-Sent Events.

    The response is a text/event-stream where each frame is one of:
        data: {"token": "<str>"}   — next token from the model
        data: {"error": "<str>"}   — error encountered mid-stream
        data: [DONE]               — stream complete

    The client should accumulate tokens until [DONE] is received.

    Args:
        request: ChatRequest with conversation history and current query.

    Returns:
        StreamingResponse with media_type="text/event-stream".
    """
    def generate():
        try:
            for token in stream_chat(request.messages, request.query):
                # Each token is JSON-encoded to safely handle special characters.
                yield f"data: {json.dumps({'token': token})}\n\n"
        except Exception as e:
            # Errors mid-stream can't use HTTP status codes (headers already sent),
            # so we send them as a special SSE frame the client checks for.
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
        # The [DONE] sentinel tells the client the stream has ended.
        yield "data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")
