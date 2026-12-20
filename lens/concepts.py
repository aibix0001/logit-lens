"""Verify the paper references in the concept map.

For every reference: the page must load, the anchor of the deep link must exist
in the page, and the heading at that anchor must equal the stored section
heading exactly (after collapsing whitespace).
"""

from __future__ import annotations

import json
import re
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
REQUIRED_REF_FIELDS = ("paper", "organisation", "year", "anthropic", "section", "covers", "url")


class _Headings(HTMLParser):
    """Collects, for every element id, the heading that the id sits on or in,
    or else the first heading that follows it (as with <section id> on arXiv)."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.heading_of: dict[str, str] = {}
        self._in_heading = False
        self._text: list[str] = []
        self._ids_here: list[str] = []
        self._ids_waiting: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("annotation", "script", "style"):
            self._skip += 1
        ids = [v for k, v in attrs if k in ("id", "name") and v]
        if tag in HEADINGS:
            self._in_heading, self._text, self._ids_here = True, [], ids
        elif self._in_heading:
            self._ids_here += ids
        else:
            self._ids_waiting += ids

    def handle_endtag(self, tag):
        if tag in ("annotation", "script", "style"):
            self._skip = max(0, self._skip - 1)
        if tag in HEADINGS and self._in_heading:
            text = re.sub(r"\s+", " ", "".join(self._text)).strip()
            for i in self._ids_here + self._ids_waiting:
                self.heading_of.setdefault(i, text)
            self._in_heading, self._ids_waiting = False, []

    def handle_data(self, data):
        if self._in_heading and not self._skip:
            self._text.append(data)


def fetch(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; concept-map-check)"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read().decode("utf-8", errors="replace")


def heading_at(html: str, anchor: str) -> str | None:
    parser = _Headings()
    parser.feed(html)
    return parser.heading_of.get(anchor)


def verify(concepts: dict, fetcher=fetch) -> list[str]:
    problems, pages = [], {}
    for concept in concepts["concepts"]:
        cid = concept.get("id", "?")
        for field in ("id", "term", "summary", "definition", "references"):
            if not concept.get(field):
                problems.append(f"{cid}: missing {field}")
        for ref in concept.get("references", []):
            missing = [f for f in REQUIRED_REF_FIELDS if ref.get(f) in (None, "")]
            if missing:
                problems.append(f"{cid}: reference missing {missing}")
                continue
            page, _, anchor = ref["url"].partition("#")
            if not anchor:
                problems.append(f"{cid}: {ref['url']} is not a deep link to a section")
                continue
            try:
                if page not in pages:
                    pages[page] = fetcher(page)
            except Exception as exc:  # network errors are reported, not raised
                problems.append(f"{cid}: {page} did not load ({exc})")
                continue
            found = heading_at(pages[page], anchor)
            if found is None:
                problems.append(f"{cid}: no anchor #{anchor} in {page}")
            elif found != ref["section"]:
                problems.append(f"{cid}: heading at #{anchor} is {found!r}, stored {ref['section']!r}")
    return problems


def verify_file(path: Path) -> list[str]:
    return verify(json.loads(path.read_text()))
