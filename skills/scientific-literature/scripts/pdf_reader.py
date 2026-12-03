"""Download an open-access PDF and convert its text to Markdown.

Only the first pages are converted, and the download is capped in size, so
a very long or very large document cannot exhaust the agent's context or
memory.
"""

import contextlib
import sys
from collections.abc import Callable
from typing import Any, Optional

import pymupdf
import pymupdf4llm
from web_download import REQUEST_TIMEOUT_SECONDS, download_https

MAX_PDF_BYTES = 15 * 1024 * 1024
MAX_PAGES = 40
DEFAULT_MAX_CHARS = 12000
MAX_CHARS_LIMIT = 40000

FetchBytes = Callable[[str], bytes]


def fetch_bytes(url: str, timeout: float = REQUEST_TIMEOUT_SECONDS) -> bytes:
    """Download a PDF over HTTPS, refusing files larger than MAX_PDF_BYTES.

    Parameters
    ----------
    url : str
        An HTTPS URL of a PDF.
    timeout : float
        Seconds to wait for the server before giving up.

    Returns
    -------
    bytes
        The file content.

    Raises
    ------
    ValueError
        If the URL does not use HTTPS, or the file is too large.
    OSError
        If the network request fails or times out.
    """
    return download_https(url, MAX_PDF_BYTES, timeout)


def pdf_to_markdown(data: bytes, max_pages: int = MAX_PAGES) -> dict[str, Any]:
    """Convert the first pages of a PDF to Markdown text.

    Parameters
    ----------
    data : bytes
        The PDF file content.
    max_pages : int
        Pages to convert, from the first one.

    Returns
    -------
    dict[str, Any]
        ``text``: the Markdown text. ``pages_read``: how many pages were
        converted. ``pages_total``: how many pages the document has.

    Raises
    ------
    ValueError
        If the bytes are not a readable PDF.
    """
    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except (pymupdf.FileDataError, RuntimeError) as error:
        raise ValueError("the file is not a readable PDF") from error
    if not document.is_pdf or document.page_count == 0:
        document.close()
        raise ValueError("the file is not a readable PDF")
    try:
        total = document.page_count
        pages = list(range(min(total, max_pages)))
        with contextlib.redirect_stdout(sys.stderr):
            text = pymupdf4llm.to_markdown(document, pages=pages)
    finally:
        document.close()
    return {"text": text, "pages_read": len(pages), "pages_total": total}


def read_pdf(
    url: str,
    max_chars: int = DEFAULT_MAX_CHARS,
    fetch: Optional[FetchBytes] = None,
) -> dict[str, Any]:
    """Download a PDF and return its text, cut to a maximum length.

    Parameters
    ----------
    url : str
        An HTTPS URL of an open-access PDF.
    max_chars : int
        Maximum characters of text to return, from 1 to MAX_CHARS_LIMIT.
    fetch : Optional[FetchBytes]
        Function that downloads a URL. None uses ``fetch_bytes``.

    Returns
    -------
    dict[str, Any]
        ``url``, ``text`` (cut to max_chars), ``truncated`` (whether the cut
        happened), ``pages_read`` and ``pages_total``.

    Raises
    ------
    ValueError
        If the URL or the length is invalid, or the file is not a readable PDF.
    OSError
        If the PDF cannot be downloaded.

    Example
    -------
    >>> read_pdf("http://example.org/paper.pdf")
    Traceback (most recent call last):
    ...
    ValueError: only HTTPS URLs are allowed
    """
    if not 1 <= max_chars <= MAX_CHARS_LIMIT:
        raise ValueError(f"max_chars must be between 1 and {MAX_CHARS_LIMIT}")
    download = fetch or fetch_bytes
    if not url.startswith("https://"):
        raise ValueError("only HTTPS URLs are allowed")
    converted = pdf_to_markdown(download(url))
    text = converted["text"]
    return {
        "url": url,
        "text": text[:max_chars],
        "truncated": len(text) > max_chars,
        "pages_read": converted["pages_read"],
        "pages_total": converted["pages_total"],
    }


def main(arguments: Optional[list[str]] = None) -> int:
    """Read a PDF from the command line and print its text.

    Parameters
    ----------
    arguments : Optional[list[str]]
        Command line arguments, the PDF URL. None reads ``sys.argv``.

    Returns
    -------
    int
        0 on success, 1 when the URL or the file is not usable.
    """
    if not arguments or len(arguments) != 1:
        print("Usage: pdf_reader.py <https-url-of-pdf>", file=sys.stderr)
        return 1
    try:
        result = read_pdf(arguments[0])
    except (ValueError, OSError) as error:
        print(f"Read failed: {error}", file=sys.stderr)
        return 1
    print(result["text"])
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))
