"""
Concrete tools for our use case: Job Copilot.

Notice the SANDBOX: the agent can read only from data/ and output/, and write only
to output/. This is your first guardrail — never give an agent more power than the task needs
(principle of least privilege).
"""
from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

from .tools import tool

ROOT = Path(__file__).resolve().parent.parent
READ_DIRS = [ROOT / "data", ROOT / "output"]
WRITE_DIR = ROOT / "output"


def _safe(path: str, allowed: list[Path]) -> Path:
    p = (ROOT / path).resolve()
    if not any(p.is_relative_to(d.resolve()) for d in allowed):
        raise PermissionError(f"'{path}' is outside the sandbox. Allowed: {[str(d.relative_to(ROOT)) for d in allowed]}")
    return p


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
def read_file(path: str) -> str:
    """Read a text file such as the user's resume or a saved job description.

    Args:
        path: relative path, e.g. data/resume.md
    """
    return _safe(path, READ_DIRS).read_text(encoding="utf-8")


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
def fetch_url(url: str) -> str:
    """Download a web page (e.g. a job posting or company 'about' page) and return its readable text.

    Args:
        url: full http(s) URL
    """
    import httpx
    r = httpx.get(url, timeout=20, follow_redirects=True,
                  headers={"User-Agent": "Mozilla/5.0 (JobCopilot learning project)"})
    r.raise_for_status()
    parser = _TextExtractor()
    parser.feed(r.text)
    return re.sub(r"\s+", " ", " ".join(parser.parts))


ALL_TOOLS = [list_files, read_file, write_file, fetch_url]
