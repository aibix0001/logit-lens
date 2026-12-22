"""The library: wings, concept cards and exhibits, read from TOML files.

Layout under the library folder:

    wings.toml               [[wings]] id, title, blurb, in the order of the home page
    exhibits.toml            [[exhibits]] id, title, blurb; the id is also the route of the page
    <wing id>/<concept>.toml one concept; the file name is its id

A concept is a "stub" (its place in the library is fixed: title, wing, prerequisites)
or a "card" (also summary, body and at least one checked paper reference).
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ID = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
COMMIT = re.compile(r"^[0-9a-f]{40}$")
STATUSES = ("stub", "card")
PAPER_FIELDS = ("paper", "authors", "year", "section", "covers", "url")
CODE_FIELDS = ("repo", "commit", "path", "lines", "symbol", "shows")
LINK = re.compile(r"\[\[([^\]|]+)(?:\|[^\]]*)?\]\]")  # [[concept-id]] or [[concept-id|words]] in a text


@dataclass(frozen=True)
class Library:
    wings: list[dict]
    exhibits: list[dict]
    cards: dict[str, dict]  # by concept id; each card also carries "id" and "wing"
    load_problems: list[str] = field(default_factory=list)


def load(root: Path) -> Library:
    """Read every file. Problems of the files themselves are collected, not raised."""
    problems: list[str] = []

    def table(name: str, key: str) -> list[dict]:
        try:
            with open(root / name, "rb") as fh:
                return list(tomllib.load(fh).get(key, []))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            problems.append(f"{name}: {exc}")
            return []

    wings, exhibits = table("wings.toml", "wings"), table("exhibits.toml", "exhibits")
    known = {w.get("id") for w in wings}
    cards: dict[str, dict] = {}
    for folder in sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []:
        if folder.name not in known:
            problems.append(f"{folder.name}/: not a wing of wings.toml")
            continue
        for path in sorted(folder.glob("*.toml")):
            try:
                with open(path, "rb") as fh:
                    card = tomllib.load(fh)
            except tomllib.TOMLDecodeError as exc:
                problems.append(f"{folder.name}/{path.name}: {exc}")
                continue
            if path.stem in cards:
                problems.append(f"{path.stem}: in two wings, {cards[path.stem]['wing']} and {folder.name}")
                continue
            cards[path.stem] = {**card, "id": path.stem, "wing": folder.name}
    return Library(wings, exhibits, cards, problems)


def code_url(ref: dict) -> str:
    """The permanent link to the lines of a code reference."""
    first, last = ref["lines"]
    return f"https://github.com/{ref['repo']}/blob/{ref['commit']}/{ref['path']}#L{first}-L{last}"


def _text(card: dict, name: str) -> str:
    value = card.get(name, "")
    return value.strip() if isinstance(value, str) else ""


def check(lib: Library) -> list[str]:
    """Structure problems: everything that can be decided without the network."""
    problems = list(lib.load_problems)
    for kind, entries in (("wing", lib.wings), ("exhibit", lib.exhibits)):
        seen = set()
        for entry in entries:
            eid = entry.get("id", "")
            if not isinstance(eid, str) or not eid or eid in seen:
                problems.append(f"{kind} {eid!r}: id missing or used twice")
            seen.add(eid)
            for name in ("title", "blurb"):
                if not entry.get(name):
                    problems.append(f"{kind} {eid}: missing {name}")
    exhibits = {e.get("id") for e in lib.exhibits}

    for cid, card in lib.cards.items():
        if not ID.match(cid):
            problems.append(f"{cid}: the id must be lower-case words joined by hyphens")
        if not _text(card, "title"):
            problems.append(f"{cid}: missing title")
        status = card.get("status", "stub")
        if status not in STATUSES:
            problems.append(f"{cid}: status must be one of {STATUSES}")
        needs = card.get("needs", [])
        if not isinstance(needs, list) or len(set(needs)) != len(needs):
            problems.append(f"{cid}: needs must be a list without repeats")
            needs = []
        for need in needs:
            if need == cid or need not in lib.cards:
                problems.append(f"{cid}: needs {need!r}, which is not another concept")
        if not isinstance(card.get("aka", []), list) or not isinstance(card.get("formula", []), list):
            problems.append(f"{cid}: aka and formula must be lists")
        if not isinstance(card.get("order", 0), int):
            problems.append(f"{cid}: order must be a whole number")
        if card.get("exhibit") is not None and card["exhibit"] not in exhibits:
            problems.append(f"{cid}: exhibit {card['exhibit']!r} is not in exhibits.toml")

        for name in ("summary", "body", "why"):
            for target in LINK.findall(_text(card, name)):
                if target not in lib.cards:
                    problems.append(f"{cid}: {name} links to {target!r}, which is not a concept")

        papers, code = card.get("papers", []), card.get("code", [])
        if status == "card":
            for name in ("summary", "body"):
                if not _text(card, name):
                    problems.append(f"{cid}: a card needs {name}")
            if not papers:
                problems.append(f"{cid}: a card needs at least one paper reference")
        for ref in papers:
            missing = [f for f in PAPER_FIELDS if ref.get(f) in (None, "")]
            if missing:
                problems.append(f"{cid}: paper reference missing {missing}")
            elif not isinstance(ref["year"], int) or not str(ref["url"]).startswith(("https://", "http://")):
                problems.append(f"{cid}: paper reference needs a whole-number year and an http(s) url")
        for ref in code:
            missing = [f for f in CODE_FIELDS if ref.get(f) in (None, "")]
            if missing:
                problems.append(f"{cid}: code reference missing {missing}")
                continue
            lines = ref["lines"]
            if not (isinstance(lines, list) and len(lines) == 2 and all(isinstance(n, int) for n in lines) and 1 <= lines[0] <= lines[1]):
                problems.append(f"{cid}: code lines must be [first, last]")
            if not COMMIT.match(str(ref["commit"])):
                problems.append(f"{cid}: code commit must be a full 40-character hash")
            if not re.match(r"^[\w.-]+/[\w.-]+$", str(ref["repo"])):
                problems.append(f"{cid}: code repo must be owner/name on GitHub")

    problems += _cycles(lib)
    return problems


def _cycles(lib: Library) -> list[str]:
    """A concept must not need itself through other concepts."""
    state: dict[str, int] = {}  # 1 = on the current path, 2 = done
    found: list[str] = []

    def visit(cid: str, path: list[str]) -> None:
        if state.get(cid) == 2:
            return
        if state.get(cid) == 1:
            loop = path[path.index(cid) :] + [cid]
            found.append("prerequisites form a loop: " + " -> ".join(loop))
            return
        state[cid] = 1
        for need in lib.cards[cid].get("needs", []):
            if need in lib.cards:
                visit(need, path + [cid])
        state[cid] = 2

    for cid in lib.cards:
        visit(cid, [])
    return found


def _order_key(card: dict) -> tuple:
    return (card.get("order", 0), card.get("title", "").lower())


def reading_order(lib: Library, wing: str) -> list[tuple[str, int]]:
    """The concepts of a wing, prerequisites first, with their depth inside the wing.

    Depth 0 needs nothing from this wing; otherwise one more than its deepest
    prerequisite in the wing. Within the same readiness, `order` and then the title decide.
    """
    inside = {cid: c for cid, c in lib.cards.items() if c["wing"] == wing}
    depth: dict[str, int] = {}
    out: list[tuple[str, int]] = []
    left = dict(inside)
    while left:
        ready = [c for c in left.values() if all(n not in left for n in c.get("needs", []) if n in inside)]
        if not ready:  # a loop; reported by check(), here only kept from hanging
            ready = list(left.values())
        nxt = min(ready, key=_order_key)
        cid = nxt["id"]
        depth[cid] = 1 + max((depth[n] for n in nxt.get("needs", []) if n in depth), default=-1)
        out.append((cid, depth[cid]))
        del left[cid]
    return out


def index(lib: Library) -> dict:
    """Everything the home page, the wing pages, the maps and the search need."""
    concepts, wings = {}, []
    for wing in lib.wings:
        order = reading_order(lib, wing["id"])
        wings.append({**wing, "concepts": [cid for cid, _ in order]})
        for cid, depth in order:
            card = lib.cards[cid]
            concepts[cid] = {
                "title": card.get("title", cid),
                "aka": card.get("aka", []),
                "wing": card["wing"],
                "summary": _text(card, "summary"),
                "status": card.get("status", "stub"),
                "needs": card.get("needs", []),
                "exhibit": card.get("exhibit"),
                "depth": depth,
            }
    return {"wings": wings, "exhibits": lib.exhibits, "concepts": concepts}


def card(lib: Library, cid: str) -> dict | None:
    """One concept in full, with the concepts that build on it and the links of its code references."""
    found = lib.cards.get(cid)
    if found is None:
        return None
    return {
        "id": cid,
        "wing": found["wing"],
        "title": found.get("title", cid),
        "aka": found.get("aka", []),
        "status": found.get("status", "stub"),
        "summary": _text(found, "summary"),
        "body": _text(found, "body"),
        "why": _text(found, "why"),
        "formula": found.get("formula", []),
        "needs": found.get("needs", []),
        "leads_to": sorted(
            (other for other, c in lib.cards.items() if cid in c.get("needs", [])),
            key=lambda other: _order_key(lib.cards[other]),
        ),
        "exhibit": found.get("exhibit"),
        "papers": found.get("papers", []),
        "code": [{**ref, "url": code_url(ref)} for ref in found.get("code", []) if all(ref.get(f) for f in CODE_FIELDS)],
    }
