"""
sharepoint.py — Download files from SharePoint / OneDrive via Microsoft Graph API.

Overview
─────────
Like the Blob extractor, SharePoint is a storage location rather than a content
type. Files are downloaded as raw bytes and routed to the correct format extractor
via _dispatch.dispatch_bytes(). The source_type stored in the index reflects the
file's format ("pdf", "docx", etc.), not "sharepoint".

Authentication flow
────────────────────
This extractor uses the OAuth 2.0 client credentials (app-only) flow via MSAL:

  1. The Azure AD app (registered in your tenant) presents its client_id and
     client_secret to Azure AD's token endpoint.
  2. Azure AD verifies the credentials and returns a short-lived access token
     scoped to Microsoft Graph (https://graph.microsoft.com/.default).
  3. The access token is included as a Bearer token in all Graph API requests.
  4. No user sign-in is required — the app acts on its own behalf.

This flow is suitable for server-side automation where a user is not present.
It requires admin consent for the requested permissions (see setup below).

Azure AD app registration setup
─────────────────────────────────
  1. Go to Azure Portal → Azure Active Directory → App registrations → New registration.
  2. Name it (e.g. "RAG Chatbot") and register with defaults.
  3. Under API permissions → Add a permission → Microsoft Graph → Application:
       Files.Read.All   (to read files from any SharePoint site)
       — OR —
       Sites.Read.All   (broader; includes site content and metadata)
  4. Click "Grant admin consent for <your tenant>".
  5. Under Certificates & secrets → New client secret. Copy the Value immediately
     (it is only shown once). This is your AZURE_CLIENT_SECRET.
  6. From the app's Overview page, copy:
       Application (client) ID → AZURE_CLIENT_ID
       Directory (tenant) ID   → AZURE_TENANT_ID

Credential security
────────────────────
The tenant_id, client_id, and client_secret are read from server-side settings
(environment variables). They are NOT accepted in the HTTP request body to
prevent credential leakage via logs or tampered requests.

File path format
─────────────────
file_path must be the server-relative path within the default Documents library:
  /Shared Documents/Reports/Annual-2024.pdf
  /Shared Documents/Presentations/Q3-Review.pptx

The leading slash is required. The "Shared Documents" prefix is the default
document library name for English-language SharePoint sites. Other language
or custom libraries may have different display names but the same internal path.

Drive selection
────────────────
SharePoint sites can have multiple document libraries (drives). The _get_default_drive_id()
helper prefers a drive with "documents" in its name (case-insensitive). If no such
drive is found, the first drive returned by the Graph API is used as a fallback.
If your organisation uses a custom library name, you may need to adapt this logic.

Dependencies: msal, httpx (both in requirements.txt).
"""

import httpx
import msal

from ._base import SourcePage
from ._dispatch import dispatch_bytes


def extract(
    site_url: str,
    file_path: str,
    tenant_id: str,
    client_id: str,
    client_secret: str,
    di_endpoint: str | None = None,
    di_key: str | None = None,
) -> tuple[list[SourcePage], str]:
    """Download a file from SharePoint and extract its text.

    Args:
        site_url:      Full SharePoint site URL.
                       Example: https://contoso.sharepoint.com/sites/Marketing
        file_path:     Server-relative path to the file within the Documents library.
                       Example: /Shared Documents/Campaigns/Q4-Brief.pdf
                       Must start with a "/" and include the library name.
        tenant_id:     Azure AD tenant (directory) ID.
                       Found in Azure Portal → Azure AD → Overview.
        client_id:     Azure AD application (client) ID.
                       Found in Azure Portal → App registrations → your app → Overview.
        client_secret: Client secret value (not the secret ID).
                       Found in App registrations → Certificates & secrets.
        di_endpoint:   Optional Azure Document Intelligence endpoint.
                       Forwarded to dispatch_bytes() for image files and
                       scanned/image-only PDFs.
        di_key:        Optional Azure Document Intelligence key.

    Returns:
        Tuple of (pages, source_type) — same contract as dispatch_bytes().
        source_type reflects the file's format, not "sharepoint".

    Raises:
        RuntimeError:          MSAL token acquisition failed (bad credentials,
                               wrong tenant, or admin consent not granted).
        httpx.HTTPStatusError: Graph API returned 404 (file not found),
                               403 (insufficient permissions), etc.
        ValueError:            The file's extension is not in SUPPORTED_EXTENSIONS.
    """
    token = _acquire_token(tenant_id, client_id, client_secret)
    headers = {"Authorization": f"Bearer {token}"}

    site_id = _get_site_id(site_url, headers)
    drive_id = _get_default_drive_id(site_id, headers)
    file_bytes = _download_file(site_id, drive_id, file_path, headers)

    # Extract the filename from the path for extension-based type detection.
    # "/Shared Documents/Reports/Q4.pdf" → "Q4.pdf"
    filename = file_path.rsplit("/", 1)[-1] if "/" in file_path else file_path

    return dispatch_bytes(
        file_bytes, filename, di_endpoint=di_endpoint, di_key=di_key
    )


# ── Internal helpers ──────────────────────────────────────────────────────────

def _acquire_token(tenant_id: str, client_id: str, client_secret: str) -> str:
    """Obtain a Microsoft Graph access token via the client credentials flow.

    Uses MSAL's ConfidentialClientApplication which handles token caching,
    automatic refresh, and retry logic internally. The returned token is
    valid for approximately 1 hour (standard Azure AD token lifetime).

    Args:
        tenant_id:     Azure AD tenant (directory) ID.
        client_id:     Azure AD application (client) ID.
        client_secret: Client secret value.

    Returns:
        Bearer access token string for use in Authorization headers.

    Raises:
        RuntimeError: If MSAL returns an error dict instead of a token.
                      The full MSAL error description is included in the message.
    """
    app = msal.ConfidentialClientApplication(
        client_id=client_id,
        authority=f"https://login.microsoftonline.com/{tenant_id}",
        client_credential=client_secret,
    )
    result = app.acquire_token_for_client(
        scopes=["https://graph.microsoft.com/.default"]
    )
    if "access_token" not in result:
        raise RuntimeError(
            "MSAL token acquisition failed. Check AZURE_TENANT_ID, "
            "AZURE_CLIENT_ID, and AZURE_CLIENT_SECRET. "
            f"Error: {result.get('error_description', result)}"
        )
    return result["access_token"]


def _get_site_id(site_url: str, headers: dict) -> str:
    """Resolve a SharePoint site URL to its Graph API internal site ID.

    The Graph API uses opaque site IDs (GUIDs) rather than URLs for all
    subsequent requests. This helper performs the one-time URL → ID lookup.

    Args:
        site_url: Full SharePoint site URL
                  (e.g. https://contoso.sharepoint.com/sites/Marketing).
        headers:  Request headers containing the Bearer token.

    Returns:
        Graph API site ID string (format: hostname,siteId,webId).
    """
    from urllib.parse import urlparse

    parsed = urlparse(site_url)
    hostname = parsed.netloc                    # e.g. "contoso.sharepoint.com"
    site_path = parsed.path.rstrip("/")         # e.g. "/sites/Marketing"

    resp = httpx.get(
        f"https://graph.microsoft.com/v1.0/sites/{hostname}:{site_path}",
        headers=headers,
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["id"]


def _get_default_drive_id(site_id: str, headers: dict) -> str:
    """Return the ID of the site's default document library (Documents drive).

    SharePoint sites can have multiple drives (document libraries). This helper
    returns the drive most likely to be the default "Documents" library by
    checking for "documents" in each drive's name (case-insensitive). Falls
    back to the first drive returned by the API if no match is found.

    Args:
        site_id: Graph API site ID as returned by _get_site_id().
        headers: Request headers containing the Bearer token.

    Returns:
        Graph API drive ID string.

    Raises:
        RuntimeError: If the site has no document libraries at all.
    """
    resp = httpx.get(
        f"https://graph.microsoft.com/v1.0/sites/{site_id}/drives",
        headers=headers,
        timeout=30,
    )
    resp.raise_for_status()
    drives: list[dict] = resp.json().get("value", [])

    if not drives:
        raise RuntimeError("No document libraries found on the SharePoint site.")

    # Prefer a drive named "Documents" (English default); fall back to first.
    for drive in drives:
        if "documents" in drive.get("name", "").lower():
            return drive["id"]

    return drives[0]["id"]


def _download_file(
    site_id: str, drive_id: str, file_path: str, headers: dict
) -> bytes:
    """Download a file from SharePoint via its server-relative path.

    The Graph API's /root:{path}:/content endpoint redirects to a
    time-limited pre-authenticated download URL. httpx follows the redirect
    automatically with follow_redirects=True, returning the raw file bytes.

    Args:
        site_id:   Graph API site ID.
        drive_id:  Graph API drive (document library) ID.
        file_path: Server-relative path to the file (e.g. /Shared Documents/file.pdf).
        headers:   Request headers containing the Bearer token.

    Returns:
        Raw bytes of the downloaded file.

    Raises:
        httpx.HTTPStatusError: 404 if file not found, 403 if access denied.
    """
    resp = httpx.get(
        f"https://graph.microsoft.com/v1.0/sites/{site_id}"
        f"/drives/{drive_id}/root:{file_path}:/content",
        headers=headers,
        follow_redirects=True,  # Graph redirects to a CDN download URL.
        timeout=60,             # Large files may take > 30 s to download.
    )
    resp.raise_for_status()
    return resp.content
