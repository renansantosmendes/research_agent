"""Tests for the PDF reader of the scientific literature skill."""

import pymupdf
import pytest
from skills_path import ROOT

from agent.tools import load_module

PDF_READER_SCRIPT = ROOT / "skills" / "scientific-literature" / "scripts" / "pdf_reader.py"
pdf_reader = load_module("pdf_reader", PDF_READER_SCRIPT)


def make_pdf(page_texts: list[str]) -> bytes:
    """Build a PDF with one line of text per page.

    Parameters
    ----------
    page_texts : list[str]
        The text of each page, in order.

    Returns
    -------
    bytes
        The PDF file content.
    """
    document = pymupdf.open()
    for text in page_texts:
        page = document.new_page()
        page.insert_textbox(pymupdf.Rect(72, 72, 520, 760), text, fontsize=9)
    content = document.tobytes()
    document.close()
    return content


def test_pdf_text_is_converted_to_markdown():
    data = make_pdf(["Methods: we train a graph neural network."])

    converted = pdf_reader.pdf_to_markdown(data)

    assert "graph neural network" in converted["text"]
    assert converted["pages_total"] == 1


def test_only_the_first_pages_are_converted():
    data = make_pdf(["First page about graphs.", "Second page about results."])

    converted = pdf_reader.pdf_to_markdown(data, max_pages=1)

    assert "First page" in converted["text"]
    assert "Second page" not in converted["text"]
    assert converted["pages_read"] == 1
    assert converted["pages_total"] == 2


def test_read_pdf_cuts_the_text_and_says_so():
    data = make_pdf(["word " * 500])

    result = pdf_reader.read_pdf("https://example.org/p.pdf", max_chars=100, fetch=lambda url: data)

    assert len(result["text"]) == 100
    assert result["truncated"] is True


def test_read_pdf_returns_short_text_untouched():
    data = make_pdf(["Short paper."])

    result = pdf_reader.read_pdf("https://example.org/p.pdf", fetch=lambda url: data)

    assert result["truncated"] is False
    assert "Short paper." in result["text"]


def test_read_pdf_refuses_plain_http():
    with pytest.raises(ValueError, match="HTTPS"):
        pdf_reader.read_pdf("http://example.org/p.pdf", fetch=lambda url: b"")


def test_invalid_bytes_are_reported_as_not_a_pdf():
    with pytest.raises(ValueError, match="not a readable PDF"):
        pdf_reader.read_pdf("https://example.org/p.pdf", fetch=lambda url: b"<html>blocked</html>")


@pytest.mark.parametrize("max_chars", [0, pdf_reader.MAX_CHARS_LIMIT + 1])
def test_max_chars_is_checked(max_chars):
    with pytest.raises(ValueError, match="max_chars"):
        pdf_reader.read_pdf("https://example.org/p.pdf", max_chars=max_chars, fetch=lambda url: b"")


def test_fetch_refuses_files_over_the_size_limit(monkeypatch: pytest.MonkeyPatch):
    class BigResponse:
        """A response that always returns more bytes than the limit."""

        def read(self, size: int = -1) -> bytes:
            """Return bytes past the size limit.

            Parameters
            ----------
            size : int
                How many bytes the caller asked for.

            Returns
            -------
            bytes
                One byte more than the caller asked for.
            """
            return b"x" * size

        def __enter__(self):
            """Enter the context."""
            return self

        def __exit__(self, *args) -> bool:
            """Leave the context without suppressing errors.

            Parameters
            ----------
            *args
                Exception information, ignored.

            Returns
            -------
            bool
                False, so errors propagate.
            """
            return False

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: BigResponse())

    with pytest.raises(ValueError, match="larger than"):
        pdf_reader.fetch_bytes("https://example.org/huge.pdf")
