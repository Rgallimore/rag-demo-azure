"""
main.py — FastAPI application with endpoints for all ingestion source types.

Routes
──────
    GET  /                              Serve the chat UI.
    POST /ingest/file                   Upload a file (PDF, DOCX, PPTX, XLSX, TXT, images).
    POST /ingest/url                    Ingest a web page by URL.
    POST /ingest/database               Ingest SQL query results.
    POST /ingest/blob                   Ingest a file from Azure Blob Storage.
    POST /ingest/sharepoint             Ingest a file from SharePoint / OneDrive.
    GET  /documents                     List all indexed sources.
    DELETE /documents/{source}          Remove a source from the index.
    POST /chat                          RAG chat with streaming SSE response.

All /ingest/* endpoints return the same summary shape:
    {"source": str, "source_type": str, "pages": int, "chunks": int}

GET /documents returns:
    {"documents": [{"source": str, "source_type": str}, ...]}
"""

import json
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .chat import stream_chat
from .extractors import SUPPORTED_EXTENSIONS
from .ingest import (
    delete_document,
    ingest_blob,
    ingest_database,
    ingest_file,
    ingest_sharepoint,
    ingest_url,
    list_documents,
)

app = FastAPI(
    title="RAG Chatbot",
    description=(
        "Multi-source Retrieval-Augmented Generation chatbot powered by "
        "Azure AI Foundry, Azure AI Search, and GPT-4o."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_static = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(_static)), name="static")


# ── Request / response models ─────────────────────────────────────────────────

class ChatRequest(BaseModel):
    """Body for POST /chat."""
    messages: list[dict]
    query: str
    roles: list[str] = ["public"]


class UrlRequest(BaseModel):
    """Body for POST /ingest/url."""
    url: str
    allowed_roles: list[str] = ["public"]


class DatabaseRequest(BaseModel):
    """Body for POST /ingest/database.

    Attributes:
        connection_string: SQLAlchemy database URL.
        query:             SQL SELECT statement to execute.
        label:             Human-readable name stored in the index as the source
                           identifier (e.g. "crm_db/open_tickets").
    """
    connection_string: str
    query: str
    label: str
    allowed_roles: list[str] = ["public"]


class BlobRequest(BaseModel):
    """Body for POST /ingest/blob.

    The storage connection string is read from server-side settings
    (AZURE_STORAGE_CONNECTION_STRING) and is not part of this request body.
    """
    container: str
    blob_path: str
    allowed_roles: list[str] = ["public"]


class SharePointRequest(BaseModel):
    """Body for POST /ingest/sharepoint.

    SharePoint credentials (tenant_id, client_id, client_secret) are read from
    server-side settings and are not part of this request body.

    Attributes:
        site_url:  Full SharePoint site URL
                   (e.g. https://contoso.sharepoint.com/sites/MyTeam).
        file_path: Server-relative path within the Documents library
                   (e.g. /Shared Documents/Reports/Q4.pdf).
    """
    site_url: str
    file_path: str
    allowed_roles: list[str] = ["public"]


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def root():
    """Serve the single-page chat UI."""
    return (_static / "index.html").read_text(encoding="utf-8")


@app.post("/ingest/file", summary="Ingest an uploaded file")
async def ingest_file_endpoint(
    file: UploadFile = File(...),
    allowed_roles: str = Form(default="public"),
):
    """Accept a file upload and run the ingestion pipeline.

    Supported formats: PDF, DOCX, PPTX, XLSX, TXT, MD, CSV,
    JPG, PNG, TIFF, BMP, WEBP (images require Document Intelligence).

    Max file size: 50 MB.
    """
    ext = (file.filename or "").lower().rsplit(".", 1)[-1] if "." in (file.filename or "") else ""
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '.{ext}'. "
                   f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    contents = await file.read()
    if len(contents) > 50 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large (max 50 MB).")

    roles = [r.strip() for r in allowed_roles.split(",") if r.strip()]
    try:
        return ingest_file(contents, file.filename, allowed_roles=roles or ["public"])
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest/url", summary="Ingest a web page")
async def ingest_url_endpoint(req: UrlRequest):
    """Fetch a URL and ingest its text content."""
    try:
        return ingest_url(req.url, allowed_roles=req.allowed_roles)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest/database", summary="Ingest SQL query results")
async def ingest_database_endpoint(req: DatabaseRequest):
    """Execute a SQL SELECT query and ingest the result rows."""
    try:
        return ingest_database(req.connection_string, req.query, req.label, allowed_roles=req.allowed_roles)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest/blob", summary="Ingest a file from Azure Blob Storage")
async def ingest_blob_endpoint(req: BlobRequest):
    """Download a blob from Azure Storage and ingest it.

    Requires AZURE_STORAGE_CONNECTION_STRING to be set in the server's .env.
    """
    try:
        return ingest_blob(req.container, req.blob_path, allowed_roles=req.allowed_roles)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest/sharepoint", summary="Ingest a file from SharePoint")
async def ingest_sharepoint_endpoint(req: SharePointRequest):
    """Download a file from SharePoint / OneDrive and ingest it.

    Requires AZURE_TENANT_ID, AZURE_CLIENT_ID, AZURE_CLIENT_SECRET in .env.
    """
    try:
        return ingest_sharepoint(req.site_url, req.file_path, allowed_roles=req.allowed_roles)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/documents", summary="List all indexed sources")
async def get_documents():
    """Return metadata for all distinct sources in the index.

    Returns:
        {"documents": [{"source": str, "source_type": str}, ...]}
    """
    return {"documents": list_documents()}


@app.delete("/documents/{source:path}", summary="Remove a source from the index")
async def remove_document(source: str):
    """Delete all index chunks for the given source identifier.

    Returns:
        {"deleted": int, "source": str}
    """
    count = delete_document(source)
    return {"deleted": count, "source": source}


@app.post("/chat", summary="RAG chat (streaming SSE)")
async def chat(request: ChatRequest):
    """Run the RAG pipeline and stream GPT-4o tokens as Server-Sent Events.

    Each SSE frame is one of:
        data: {"token": "<str>"}   — next token
        data: {"error": "<str>"}   — error mid-stream
        data: [DONE]               — stream complete
    """
    def generate():
        try:
            for token in stream_chat(request.messages, request.query, user_roles=request.roles):
                yield f"data: {json.dumps({'token': token})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")
