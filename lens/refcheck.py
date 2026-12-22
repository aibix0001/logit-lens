"""Check the references of the library against their sources, and help to write them.

A paper reference holds when the page loads and the heading at the anchor of the
link equals the stored section heading (as in `lens.concepts`). A link to a PDF
names a page (`#page=7`); it holds when that page contains the heading.

A code reference holds when the file at the pinned commit contains the stored
symbol within the stored lines.

The same module lists the headings of a page, prints the text of one section and
searches a repository at a pinned commit, so that a reference can be written from
what the source says and not from memory.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import subprocess
import time
import unicodedata
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

from lens.concepts import HEADINGS, heading_at
from lens.library import Library

USER_AGENT = "Mozilla/5.0 (compatible; concept-map-check)"
SKIPPED = ("annotation", "script", "style")


def fetch_bytes(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


class Pages:
    """Fetches pages and files. With a cache folder, an answer is kept on disk and
    reused: for `max_age_days`, or for ever when the caller says the content cannot change."""

    def __init__(self, cache_dir: Path | None = None, max_age_days: float = 30, fetcher=fetch_bytes, pause: float = 1.0):
        self.cache_dir, self.max_age, self.fetcher, self.pause = cache_dir, max_age_days * 86400, fetcher, pause
        self._memory: dict[str, bytes] = {}

    def get(self, url: str, forever: bool = False) -> bytes:
        if url in self._memory:
            return self._memory[url]
        path = self.cache_dir / hashlib.sha256(url.encode()).hexdigest() if self.cache_dir else None
        if path and path.is_file() and (forever or time.time() - path.stat().st_mtime < self.max_age):
            data = path.read_bytes()
        else:
            data = self.fetcher(url)
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            time.sleep(self.pause)  # be a polite reader of other people's servers
        self._memory[url] = data
        return data


# ---- papers


def _squeezed(text: str) -> str:
    """Without any white space: PDF text breaks words and lines in arbitrary places.

    Compatibility characters are replaced by their plain form first, because PDF text
    holds ligatures such as the single character for "fi".
    """
    return "".join(unicodedata.normalize("NFKC", text).split())


def pdf_pages(data: bytes) -> list[str]:
    from pypdf import PdfReader  # a development dependency: only the checker reads PDFs

    return [page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages]


def check_paper(ref: dict, pages: Pages) -> str | None:
    """The problem of one paper reference, or None."""
    page, _, anchor = ref["url"].partition("#")
    if not anchor:
        return f"{ref['url']} is not a deep link to a section"
    try:
        data = pages.get(page)
    except Exception as exc:  # network errors are reported, not raised
        return f"{page} did not load ({exc})"
    if anchor.startswith("page="):
        try:
            number = int(anchor.removeprefix("page="))
            texts = pdf_pages(data)
        except Exception as exc:
            return f"{page} could not be read as a PDF ({exc})"
        if not 1 <= number <= len(texts):
            return f"{page} has {len(texts)} pages, the link names page {number}"
        if _squeezed(ref["section"]) not in _squeezed(texts[number - 1]):
            return f"page {number} of {page} does not hold the heading {ref['section']!r}"
        return None
    found = heading_at(data.decode("utf-8", errors="replace"), anchor)
    if found is None:
        return f"no anchor #{anchor} in {page}"
    if found != ref["section"]:
        return f"heading at #{anchor} is {found!r}, stored {ref['section']!r}"
    return None


class _Outline(HTMLParser):
    """The headings of a page in order, each with its anchors, its level and the text below it."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.sections: list[dict] = []
        self._in_heading = False
        self._level = 0
        self._text: list[str] = []
        self._ids_here: list[str] = []
        self._ids_waiting: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in SKIPPED:
            self._skip += 1
        ids = [v for k, v in attrs if k in ("id", "name") and v]
        if tag in HEADINGS:
            self._in_heading, self._level, self._text, self._ids_here = True, int(tag[1]), [], ids
        elif self._in_heading:
            self._ids_here += ids
        else:
            self._ids_waiting += ids

    def handle_endtag(self, tag):
        if tag in SKIPPED:
            self._skip = max(0, self._skip - 1)
        if tag in HEADINGS and self._in_heading:
            heading = re.sub(r"\s+", " ", "".join(self._text)).strip()
            self.sections.append({"anchors": self._ids_here + self._ids_waiting, "on_heading": bool(self._ids_here), "level": self._level, "heading": heading, "text": []})
            self._in_heading, self._ids_waiting = False, []

    def handle_data(self, data):
        if self._skip:
            return
        if self._in_heading:
            self._text.append(data)
        elif self.sections:
            self.sections[-1]["text"].append(data)


def outline(html: str) -> list[dict]:
    parser = _Outline()
    parser.feed(html)
    return parser.sections


def toc(html: str) -> list[tuple[str, int, str]]:
    """(anchor, level, heading) for every heading that a link can point to. The anchor is
    one that `heading_at` resolves to this heading: an id on the heading, or else the id
    nearest before it (the enclosing section on arXiv pages)."""
    out = []
    for s in outline(html):
        if s["anchors"] and s["heading"]:
            out.append((s["anchors"][0] if s["on_heading"] else s["anchors"][-1], s["level"], s["heading"]))
    return out


def section_text(html: str, anchor: str) -> str | None:
    """The text under the heading of an anchor, with its sub-sections, up to the next
    heading of the same or a higher level."""
    sections = outline(html)
    for i, s in enumerate(sections):
        if anchor in s["anchors"]:
            parts = list(s["text"])
            for later in sections[i + 1 :]:
                if later["level"] <= s["level"]:
                    break
                parts += ["\n\n## ", later["heading"], "\n"] + later["text"]
            text = "".join(parts)
            return re.sub(r"\n\s*\n\s*", "\n\n", re.sub(r"[ \t]+", " ", text)).strip()
    return None


# ---- code


def raw_url(repo: str, commit: str, path: str) -> str:
    return f"https://raw.githubusercontent.com/{repo}/{commit}/{path}"


def check_code(ref: dict, pages: Pages) -> str | None:
    """The problem of one code reference, or None."""
    where = f"{ref['repo']}@{ref['commit'][:7]}:{ref['path']}"
    try:
        lines = pages.get(raw_url(ref["repo"], ref["commit"], ref["path"]), forever=True).decode("utf-8", errors="replace").splitlines()
    except Exception as exc:
        return f"{where} did not load ({exc})"
    first, last = ref["lines"]
    if last > len(lines):
        return f"{where} has {len(lines)} lines, the reference names lines {first}-{last}"
    if ref["symbol"] not in "\n".join(lines[first - 1 : last]):
        return f"lines {first}-{last} of {where} do not hold {ref['symbol']!r}"
    return None


def repo_head(repo: str) -> str:
    """The commit of the default branch now. A reference is pinned to it once, when it is written."""
    out = subprocess.run(["git", "ls-remote", f"https://github.com/{repo}.git", "HEAD"], capture_output=True, text=True, timeout=60, check=True)
    return out.stdout.split()[0]


def repo_files(repo: str, commit: str, pages: Pages) -> list[str]:
    data = json.loads(pages.get(f"https://api.github.com/repos/{repo}/git/trees/{commit}?recursive=1", forever=True))
    return [entry["path"] for entry in data.get("tree", []) if entry.get("type") == "blob"]


def grep_file(repo: str, commit: str, path: str, pattern: str, pages: Pages) -> list[tuple[int, str]]:
    text = pages.get(raw_url(repo, commit, path), forever=True).decode("utf-8", errors="replace")
    rx = re.compile(pattern)
    return [(n, line) for n, line in enumerate(text.splitlines(), 1) if rx.search(line)]


# ---- the whole library


def verify(lib: Library, pages: Pages, only: set[str] | None = None) -> list[str]:
    """Problems of the paper and code references. `only` limits the check to some concepts."""
    problems = []
    for cid, card in lib.cards.items():
        if only is not None and cid not in only:
            continue
        for ref in card.get("papers", []):
            if ref.get("url") and ref.get("section"):
                problem = check_paper(ref, pages)
                if problem:
                    problems.append(f"{cid}: {problem}")
        for ref in card.get("code", []):
            if all(ref.get(f) for f in ("repo", "commit", "path", "lines", "symbol")):
                problem = check_code(ref, pages)
                if problem:
                    problems.append(f"{cid}: {problem}")
    return problems
