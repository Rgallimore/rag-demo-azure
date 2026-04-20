"""
database.py — Extract text from SQL database query results via SQLAlchemy.

How it works
─────────────
The caller provides a SQLAlchemy connection string and a SELECT query. This
extractor connects to the database, executes the query, fetches all rows, and
formats them as human-readable "column: value" strings. Rows are then grouped
into fixed-size batches (SourcePages) so each page stays within the embedding
model's token limit.

Row formatting
───────────────
Each row is converted to a multi-line string:
    customer_id: 1042
    name: Acme Corp
    status: active
    revenue: 150000

Rows are separated from each other by "---" horizontal rules within each batch
page. This formatting gives GPT-4o enough structure to quote specific fields
accurately in its answers.

Null value handling:
    NULL/None fields are omitted entirely rather than rendered as "column: None".
    Omitting them keeps the text compact and prevents the language model from
    treating "None" as meaningful data.

Batch sizing
─────────────
ROWS_PER_BATCH = 50 rows per SourcePage. The rationale:
  - At ~100 chars/row, 50 rows ≈ 5000 chars ≈ 1250 tokens.
  - This is well within text-embedding-ada-002's 8192-token limit.
  - Smaller batches (10–20) produce more targeted retrieval but more API calls.
  - Larger batches (100+) risk exceeding token limits for wide tables.
  Adjust ROWS_PER_BATCH up or down based on your table's average row width.

Supported databases (via SQLAlchemy drivers)
─────────────────────────────────────────────
  SQLite:      sqlite:///path/to/file.db          (no extra driver needed)
  PostgreSQL:  postgresql+psycopg2://user:pass@host/db    (pip install psycopg2-binary)
  MySQL:       mysql+pymysql://user:pass@host/db          (pip install pymysql)
  SQL Server:  mssql+pyodbc://user:pass@host/db?driver=…  (pip install pyodbc)
  Oracle:      oracle+cx_oracle://user:pass@host/service  (pip install cx_Oracle)

Security note
──────────────
The connection string and query are executed as-is. This endpoint should only be
accessible to trusted users. Do NOT expose the /ingest/database endpoint publicly.
Consider adding API key authentication in production.

Connection pooling note
────────────────────────
engine.dispose() is called immediately after fetching all rows. This releases
the connection pool and all associated connections rather than holding them
open for the lifetime of the FastAPI process. Each ingest call gets a fresh
connection, which is appropriate for one-shot batch extraction.
"""

from ._base import SourcePage

# Rows bundled per SourcePage. See module docstring for tuning guidance.
ROWS_PER_BATCH = 50


def extract(connection_string: str, query: str) -> list[SourcePage]:
    """Execute a SQL query and convert result rows into SourcePages.

    Args:
        connection_string: SQLAlchemy database URL.
                           Format: dialect+driver://user:password@host:port/database
                           Example: postgresql+psycopg2://admin:secret@db.host/mydb
        query:             SQL SELECT statement. Only SELECT statements are
                           recommended; the function does not enforce this but
                           DML/DDL executed here would not be rolled back.

    Returns:
        List of SourcePage objects, one per row batch. Each page is prefixed
        with a "Columns: col1, col2, …" header line for context, followed by
        the formatted rows separated by "---" delimiters.
        Returns an empty list if the query returns no rows.

    Raises:
        sqlalchemy.exc.OperationalError: Connection failed (bad host, wrong
                                         credentials, database unreachable).
        sqlalchemy.exc.ProgrammingError: SQL syntax error or unknown table/column.
        sqlalchemy.exc.NoSuchModuleError: Database driver not installed
                                          (e.g. psycopg2 missing for PostgreSQL).
    """
    from sqlalchemy import create_engine, text

    engine = create_engine(connection_string)

    with engine.connect() as conn:
        result = conn.execute(text(query))
        columns = list(result.keys())
        rows = result.fetchall()

    # Release the connection pool immediately — we have all the data we need.
    engine.dispose()

    if not rows:
        return []

    # ── Format rows as readable text ──────────────────────────────────────────
    formatted: list[str] = []
    for row in rows:
        # Build "column: value" pairs, skipping None values entirely.
        parts = [
            f"{col}: {val}"
            for col, val in zip(columns, row)
            if val is not None
        ]
        if parts:
            formatted.append("\n".join(parts))

    if not formatted:
        return []

    # ── Group into batches ────────────────────────────────────────────────────
    # A column header line is prepended to every batch page so that
    # citations ("Page 3 of crm_db/customers") remain self-describing
    # when retrieved without neighbouring pages.
    col_header = "Columns: " + ", ".join(columns)

    pages: list[SourcePage] = []
    for batch_num, start in enumerate(
        range(0, len(formatted), ROWS_PER_BATCH), start=1
    ):
        batch = formatted[start : start + ROWS_PER_BATCH]
        # "---" separators between rows mirror the markdown convention used
        # in the context block built by chat.py, helping GPT-4o parse records.
        page_text = f"{col_header}\n\n" + "\n\n---\n\n".join(batch)
        pages.append(SourcePage(text=page_text, page_number=batch_num))

    return pages
