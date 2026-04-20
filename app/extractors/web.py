"""
web.py — Scrape and extract text content from web pages via HTTP.

Extraction strategy
────────────────────
Web pages mix content with boilerplate (navigation, advertisements, footers,
cookie banners).  This extractor applies two layers of cleanup:

  1. Tag removal — <script>, <style>, <nav>, <header>, <footer>, <aside>,
     and <form> elements are stripped from the DOM before any text is read.
     These elements are structural/decorative and rarely contain information
     worth indexing.

  2. Semantic container selection — the extractor prefers <main> or <article>
     elements (where most CMS systems place the page body) over <body>.
     This narrows the extraction scope and further reduces boilerplate.

Section splitting
──────────────────
Rather than treating the entire page as one large blob, the extractor splits
content at <h1> and <h2> heading boundaries.  Each heading and its following
sibling content becomes one SourcePage.

Why split by headings?
  - Improves retrieval precision: a query about "authentication" retrieves
    the "Authentication" section, not the entire API reference page.
  - Keeps SourcePage sizes reasonable: long pages (e.g. documentation) can
    have dozens of headings, each generating a focused chunk.
  - Preserves the heading text in the SourcePage (prefixed with "## "),
    so GPT-4o can reference section names accurately in its answer.

Fallback for pages without headings:
  If no <h1> or <h2> tags are found, the extractor returns the entire body
  text as a single SourcePage. The ingest chunker handles size limits.

Whitespace normalisation:
  get_text() from BeautifulSoup produces lots of consecutive blank lines.
  _normalise_whitespace() collapses runs of 3+ newlines to 2 so the text
  is readable without wasting token budget on whitespace.

Dependencies: httpx (already a core dependency), beautifulsoup4, lxml.
"""

import re

import httpx
from bs4 import BeautifulSoup

from ._base import SourcePage

# Maximum seconds to wait for the HTTP response before raising RequestError.
# Long enough for slow government/academic sites; short enough to fail fast
# on unreachable hosts.
_REQUEST_TIMEOUT = 30


def extract(url: str) -> list[SourcePage]:
    """Fetch a URL and extract its text content as one or more SourcePages.

    Args:
        url: The HTTP/HTTPS URL to fetch. Must be publicly accessible;
             authentication-protected pages are not supported.

    Returns:
        List of SourcePage objects representing the page's text sections.
        If the page is split by headings, page_number is the section index
        (1-based, in document order).  If no headings are found, returns a
        single SourcePage with page_number=1.
        Returns an empty list if the page body contains no text after
        boilerplate removal.

    Raises:
        httpx.HTTPStatusError:  The server returned a 4xx or 5xx status.
                                Raised by resp.raise_for_status().
        httpx.RequestError:     Network failure, DNS error, or timeout.
        httpx.TooManyRedirects: The URL redirected more than httpx's limit.
    """
    resp = httpx.get(url, follow_redirects=True, timeout=_REQUEST_TIMEOUT)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "lxml")

    # ── Boilerplate removal ───────────────────────────────────────────────────
    # These tags are structural/navigational and almost never contain content
    # worth indexing. Remove them from the DOM before extracting any text.
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form"]):
        tag.decompose()

    # ── Semantic container selection ──────────────────────────────────────────
    # Prefer <main> (W3C standard landmark), then <article> (common in blogs/docs),
    # then fall back to the full <body>.
    main = soup.find("main") or soup.find("article") or soup.find("body")
    if not main:
        return []

    # ── Section splitting ─────────────────────────────────────────────────────
    pages = _split_by_headings(main)
    if pages:
        return pages

    # Fallback: return the entire text as one page when no headings are found.
    raw = main.get_text(separator="\n", strip=True)
    clean = _normalise_whitespace(raw)
    return [SourcePage(text=clean, page_number=1)] if clean else []


def _split_by_headings(container) -> list[SourcePage]:
    """Split an HTML element's content into sections delimited by h1/h2 tags.

    For each <h1> or <h2> heading in the container, collects all following
    sibling elements (paragraphs, lists, tables, etc.) up to the next heading.
    Each heading + its siblings become one SourcePage.

    The heading text is prepended as "## heading" so the language model can
    refer to it in answers (e.g. "According to the 'Authentication' section…").

    Args:
        container: A BeautifulSoup Tag representing the content area.

    Returns:
        List of SourcePage objects, one per heading found, in document order.
        Returns an empty list if the container has no <h1> or <h2> tags —
        the caller then falls back to whole-page extraction.
    """
    headings = container.find_all(["h1", "h2"], recursive=True)
    if not headings:
        return []

    pages: list[SourcePage] = []

    for section_num, heading in enumerate(headings, start=1):
        title = heading.get_text(strip=True)
        content_parts: list[str] = [f"## {title}"]

        # Walk forward through the heading's siblings.
        # Stop when the next h1/h2 is encountered (it belongs to the next section).
        for sibling in heading.next_siblings:
            if getattr(sibling, "name", None) in ("h1", "h2"):
                break
            if hasattr(sibling, "get_text"):
                # Use separator=" " to avoid words running together when
                # inline elements (spans, links) are adjacent with no space.
                text = sibling.get_text(separator=" ", strip=True)
                if text:
                    content_parts.append(text)

        section_text = _normalise_whitespace("\n\n".join(content_parts))
        if section_text.strip():
            pages.append(SourcePage(text=section_text, page_number=section_num))

    return pages


def _normalise_whitespace(text: str) -> str:
    """Collapse runs of 3 or more newlines to 2, then strip leading/trailing space.

    BeautifulSoup's get_text() often produces many consecutive blank lines
    around block-level elements. This normalisation makes the output more
    token-efficient without losing paragraph structure (2 newlines = paragraph
    break is preserved; 3+ is excessive).
    """
    return re.sub(r"\n{3,}", "\n\n", text).strip()
