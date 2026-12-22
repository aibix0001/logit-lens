"""Compare the first author, the year and the title of every arXiv reference with the arXiv listing.

The reference checker (`python -m lens verify-library`) opens links, headings and code
lines; it does not look at these three fields. Run from the repository root:

    uv run python scripts/check_arxiv_fields.py <wing> [<wing> ...]

One request to the arXiv API per 80 papers. A year may be up to two years after the
submission (the year of publication).
"""
import re, sys, time, tomllib, unicodedata, urllib.error, urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

wings = sys.argv[1:]
refs = {}
for wing in wings:
    for f in sorted(Path("library", wing).glob("*.toml")):
        for p in tomllib.loads(f.read_text()).get("papers", []):
            m = re.search(r"arxiv\.org/(?:html|pdf|abs)/([a-z-]+/\d{7}|\d{4}\.\d{4,5})", p["url"])
            if m:
                refs.setdefault(m.group(1), []).append((f.stem, p["authors"], p["year"], p["paper"]))
ids = sorted(refs)
# without accents, case and the LaTeX marks that arXiv keeps in titles ("H$_2$O")
plain = lambda s: re.sub(r"[$_{}\\]", "", unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower())
ns = {"a": "http://www.w3.org/2005/Atom"}
bad = 0
for i in range(0, len(ids), 80):
    url = "http://export.arxiv.org/api/query?max_results=100&id_list=" + ",".join(ids[i : i + 80])
    for attempt in range(4):
        try:
            answer = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "lens"}), timeout=60).read()
            break
        except urllib.error.HTTPError as exc:  # arXiv answers 429 when asked too often
            if exc.code != 429 or attempt == 3:
                raise
            time.sleep(60)
    root = ET.fromstring(answer)
    for entry in root.findall("a:entry", ns):
        aid = re.sub(r"v\d+$", "", entry.find("a:id", ns).text.split("/abs/")[1])
        authors = [a.find("a:name", ns).text for a in entry.findall("a:author", ns)]
        year = int(entry.find("a:published", ns).text[:4])
        title = " ".join(entry.find("a:title", ns).text.split())
        for cid, stored, stored_year, stored_title in refs.get(aid, []):
            first = plain(authors[0].split()[-1])
            problems = []
            if first not in plain(stored):
                problems.append(f"authors {stored!r} vs listing {', '.join(authors[:3])}")
            if not 0 <= stored_year - year <= 2:
                problems.append(f"year {stored_year} vs submitted {year}")
            if plain(stored_title)[:25] != plain(title)[:25]:
                problems.append(f"title {stored_title!r} vs {title!r}")
            if problems:
                bad += 1
                print(f"{cid} [{aid}]: " + "; ".join(problems))
    time.sleep(3)
print(f"{len(ids)} arXiv papers in {sum(len(v) for v in refs.values())} references checked, {bad} with differences")
