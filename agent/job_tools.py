"""
Concrete tools for our use case: Job Copilot.

Notice the SANDBOX: the agent can read only from data/ and output/, and write only
to output/. This is your first guardrail — never give an agent more power than the task needs
(principle of least privilege).
"""
from __future__ import annotations

import os
import re
from html.parser import HTMLParser
from pathlib import Path

from .tools import tool

ROOT = Path(__file__).resolve().parent.parent
READ_DIRS = [ROOT / "data", ROOT / "output"]
WRITE_DIR = ROOT / "output"
PAGE_CHARS = 7500   # below MAX_RESULT_CHARS, so the registry never cuts off our "how to continue" note
SNIPPET_CHARS = 300


def _safe(path: str, allowed: list[Path]) -> Path:
    p = (ROOT / path).resolve()
    if not any(p.is_relative_to(d.resolve()) for d in allowed):
        raise PermissionError(f"'{path}' is outside the sandbox. Allowed: {[str(d.relative_to(ROOT)) for d in allowed]}")
    return p


def _page(text: str, offset: int) -> str:
    """One page of a long text, plus a note with the exact next call. The model should never have to guess."""
    if offset < 0 or (offset and offset >= len(text)):
        raise ValueError(f"offset {offset} is out of range, the text has {len(text)} chars")
    end = offset + PAGE_CHARS
    if end >= len(text):
        # Say it is the end: without this the real model re-read the last page to make sure
        return text[offset:] + ("\n...[end of text, nothing more to read]" if offset else "")
    return text[offset:end] + f"\n...[chars {offset}-{end} of {len(text)}. For more, call again with offset={end}]"


@tool
def list_files(directory: str = "data") -> str:
    """List files in a project directory (data or output).

    Args:
        directory: 'data' or 'output'
    """
    d = _safe(directory, READ_DIRS)
    if not d.exists():
        return "(empty)"
    return "\n".join(str(p.relative_to(ROOT)) for p in sorted(d.rglob("*")) if p.is_file()) or "(empty)"


@tool
def read_file(path: str, offset: int = 0) -> str:
    """Read a text file such as the user's resume or a saved job description.
    Long files come in pages: the end of the result tells you the offset of the next page.

    Args:
        path: relative path, e.g. data/resume.md
        offset: character to start from, 0 for the beginning
    """
    return _page(_safe(path, READ_DIRS).read_text(encoding="utf-8"), offset)


@tool
def write_file(path: str, content: str) -> str:
    """Save a report or document for the user. Only paths inside output/ are allowed.

    Args:
        path: relative path inside output/, e.g. output/gap_report.md
        content: full markdown content to write
    """
    p = _safe(path, [WRITE_DIR])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return f"Saved {len(content)} chars to {p.relative_to(ROOT)}"


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts, self._skip = [], False

    def handle_starttag(self, tag, attrs):
        self._skip = tag in ("script", "style", "noscript", "svg")

    def handle_endtag(self, tag):
        self._skip = False

    def handle_data(self, data):
        if not self._skip and data.strip():
            self.parts.append(data.strip())


@tool
def fetch_url(url: str, offset: int = 0) -> str:
    """Download a web page (e.g. a job posting or company 'about' page) and return its readable text.
    Long pages come in parts: the end of the result tells you the offset of the next part.

    Args:
        url: full http(s) URL
        offset: character to start from, 0 for the beginning
    """
    import httpx
    r = httpx.get(url, timeout=20, follow_redirects=True,
                  headers={"User-Agent": "Mozilla/5.0 (JobCopilot learning project)"})
    r.raise_for_status()
    parser = _TextExtractor()
    parser.feed(r.text)
    return _page(re.sub(r"\s+", " ", " ".join(parser.parts)), offset)


@tool
def web_search(query: str, max_results: int = 5) -> str:
    """Search the web when you do not know the URL, e.g. to research a company or its interview process.
    Returns only title, URL and a short snippet per result. To read a page in full, pass its URL to fetch_url.

    Args:
        query: specific search words, e.g. 'Nimbus AI engineering blog agents'
        max_results: how many results, 1 to 8
    """
    import httpx
    key = os.getenv("TAVILY_API_KEY")
    if not key:
        raise RuntimeError("web_search is not configured (TAVILY_API_KEY missing in .env). Do not retry; tell the user.")
    r = httpx.post("https://api.tavily.com/search", timeout=20, headers={"Authorization": f"Bearer {key}"},
                   json={"query": query, "max_results": min(max(max_results, 1), 8)})
    r.raise_for_status()
    results = r.json().get("results", [])
    if not results:
        return "No results. Try different or fewer words."
    lines = []
    for i, x in enumerate(results, 1):
        snippet = re.sub(r"\s+", " ", x.get("content") or "")
        if len(snippet) > SNIPPET_CHARS:
            snippet = snippet[:SNIPPET_CHARS] + "..."
        lines.append(f"{i}. {x.get('title')}\n   {x.get('url')}\n   {snippet}")
    return "\n".join(lines)


ALL_TOOLS = [list_files, read_file, write_file, fetch_url, web_search]
