"""
blob.py — Download files from Azure Blob Storage and extract their text.

Blob Storage as a source location, not a content type
──────────────────────────────────────────────────────
Azure Blob Storage is a file hosting service, not a file format. A blob can
contain a PDF, a DOCX, an Excel spreadsheet, or any other supported format.
This extractor's job is to:
  1. Download the blob's raw bytes using the Azure Blob Storage SDK.
  2. Delegate to the correct file-format extractor via _dispatch.dispatch_bytes().

The source_type stored in the index therefore reflects the file's actual format
("pdf", "docx", "xlsx", etc.), not "blob". This keeps citations meaningful:
"[Source: blob:reports/Q4.pdf (pdf), Page 3]" is more useful than
"[Source: blob:reports/Q4.pdf (blob), Page 3]".

Authentication
───────────────
Authentication uses a connection string, which bundles the storage account name,
account key, and endpoint suffix in a single value. The connection string is read
from the server's environment (AZURE_STORAGE_CONNECTION_STRING) and is never
accepted as part of the HTTP request body. This prevents:
  - Accidental logging of credentials in request logs.
  - Credential leakage if the API is called with a tampered body.
  - Users submitting arbitrary connection strings to unintended storage accounts.

Where to find the connection string:
  Azure Portal → Storage account → Security + networking → Access keys
  → Connection string (under key1 or key2).

Memory usage
─────────────
The blob is downloaded in its entirety with download_blob().readall() before
processing. For typical documents (PDFs, Office files) this is fine. For very
large files (> 500 MB, e.g. large CSV or data exports), consider streaming in
chunks rather than buffering the whole file.

Dependency: azure-storage-blob (in requirements.txt).
"""

from ._base import SourcePage
from ._dispatch import dispatch_bytes


def extract(
    container: str,
    blob_path: str,
    connection_string: str,
    di_endpoint: str | None = None,
    di_key: str | None = None,
) -> tuple[list[SourcePage], str]:
    """Download a blob and extract its text using the appropriate format extractor.

    Args:
        container:         Name of the Azure Blob Storage container
                           (e.g. "documents", "reports").
        blob_path:         Full path to the blob within the container.
                           May include directory prefixes separated by "/".
                           Example: "2024/Q4/annual-report.pdf"
        connection_string: Azure Storage connection string.
                           Must have at least read access to the container.
                           Read from settings; not accepted from request body.
        di_endpoint:       Optional Azure Document Intelligence endpoint.
                           Forwarded to dispatch_bytes() for image files and
                           scanned PDFs with no text layer.
        di_key:            Optional Azure Document Intelligence key.
                           Must be provided together with di_endpoint.

    Returns:
        Tuple of (pages, source_type):
          pages:       list[SourcePage] from the format extractor.
          source_type: string label of the file's format (e.g. "pdf", "xlsx").
                       Not "blob" — the actual content format is used.

    Raises:
        azure.core.exceptions.ResourceNotFoundError: The container or blob
            does not exist.
        azure.core.exceptions.ClientAuthenticationError: The connection
            string is invalid or lacks read permission.
        ValueError: The blob's file extension is not in SUPPORTED_EXTENSIONS.
    """
    from azure.storage.blob import BlobServiceClient

    service_client = BlobServiceClient.from_connection_string(connection_string)
    blob_client = service_client.get_blob_client(
        container=container, blob=blob_path
    )

    # Download the entire blob into memory as bytes.
    # readall() blocks until the download completes.
    file_bytes: bytes = blob_client.download_blob().readall()

    # Use the final path segment as the filename for extension detection.
    # "reports/2024/Q4.pdf" → "Q4.pdf"
    filename = blob_path.rsplit("/", 1)[-1] if "/" in blob_path else blob_path

    return dispatch_bytes(
        file_bytes, filename, di_endpoint=di_endpoint, di_key=di_key
    )
