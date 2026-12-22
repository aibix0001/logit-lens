import pytest

from lens import refcheck
from lens.library import Library

PAGE = """
<h1 id="top">Paper</h1>
<section id="S1"><h2><span>1 </span>Intro</h2><p id="S1.p1">Opening words.</p>
<section id="S1.SS1"><h3>1.1 Detail</h3><p>Fine <annotation>\\alpha</annotation>print.</p></section></section>
<section id="S2"><h2>2 Method</h2><p>How it works.</p></section>
"""
SOURCE = "import x\n\ndef f():\n    return 1\n"
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def pages(**answers):
    def fetcher(url):
        for part, body in answers.items():
            if part in url:
                if isinstance(body, Exception):
                    raise body
                return body
        raise OSError("not found")

    return refcheck.Pages(fetcher=fetcher, pause=0)


def paper(section, url):
    return dict(paper="P", authors="A", year=2020, section=section, covers="c", url=url)


def code(lines, symbol):
    return dict(repo="o/r", commit=COMMIT, path="m.py", lines=lines, symbol=symbol, shows="s")


def test_outline_helpers_agree_with_the_checker():
    assert refcheck.toc(PAGE) == [("top", 1, "Paper"), ("S1", 2, "1 Intro"), ("S1.SS1", 3, "1.1 Detail"), ("S2", 2, "2 Method")]
    for anchor, _, heading in refcheck.toc(PAGE):
        assert refcheck.check_paper(paper(heading, f"https://e.org/p#{anchor}"), pages(e=PAGE.encode())) is None
    text = refcheck.section_text(PAGE, "S1")
    assert "Opening words." in text and "## 1.1 Detail" in text and "Fine print." in text and "How it works" not in text
    assert refcheck.section_text(PAGE, "S9") is None


def test_paper_reference_problems():
    p = pages(e=PAGE.encode(), down=OSError("down"))
    assert "heading at #S2" in refcheck.check_paper(paper("2 Methods", "https://e.org/p#S2"), p)
    assert "no anchor" in refcheck.check_paper(paper("2 Method", "https://e.org/p#S7"), p)
    assert "not a deep link" in refcheck.check_paper(paper("2 Method", "https://e.org/p"), p)
    assert "did not load" in refcheck.check_paper(paper("2 Method", "https://down.org/p#S2"), p)


def test_pdf_reference_is_checked_on_its_page(monkeypatch):
    monkeypatch.setattr(refcheck, "pdf_pages", lambda data: ["Title page", "3.2 Byte Pair\nEnco ding (BPE)\ntext"])
    p = pages(e=b"%PDF")
    assert refcheck.check_paper(paper("3.2 Byte Pair Encoding (BPE)", "https://e.org/p.pdf#page=2"), p) is None
    assert "does not hold" in refcheck.check_paper(paper("3.2 Byte Pair Encoding (BPE)", "https://e.org/p.pdf#page=1"), p)
    assert "has 2 pages" in refcheck.check_paper(paper("x", "https://e.org/p.pdf#page=3"), p)


def test_pdf_ligatures_do_not_hide_a_heading(monkeypatch):
    monkeypatch.setattr(refcheck, "pdf_pages", lambda data: ["3.1 Recti\ufb01er Neurons\ntext"])
    assert refcheck.check_paper(paper("3.1 Rectifier Neurons", "https://e.org/p.pdf#page=1"), pages(e=b"%PDF")) is None


def test_code_reference_needs_the_symbol_within_the_lines():
    p = pages(**{"raw.githubusercontent.com/o/r/" + COMMIT + "/m.py": SOURCE.encode()})
    assert refcheck.check_code(code([3, 4], "def f"), p) is None
    assert "do not hold" in refcheck.check_code(code([1, 2], "def f"), p)
    assert "has 4 lines" in refcheck.check_code(code([3, 9], "def f"), p)
    assert "did not load" in refcheck.check_code({**code([3, 4], "def f"), "path": "gone.py"}, p)
    assert refcheck.grep_file("o/r", COMMIT, "m.py", r"^def ", p) == [(3, "def f():")]


def test_verify_reports_per_concept_and_can_be_limited():
    lib = Library([], [], {
        "good": {"papers": [paper("2 Method", "https://e.org/p#S2")], "code": []},
        "bad": {"papers": [paper("Wrong", "https://e.org/p#S2")], "code": []},
    })  # fmt: skip
    p = pages(e=PAGE.encode())
    assert [x.split(":")[0] for x in refcheck.verify(lib, p)] == ["bad"]
    assert refcheck.verify(lib, p, only={"good"}) == []


def test_pages_are_fetched_once_and_kept_on_disk(tmp_path):
    calls = []

    def fetcher(url):
        calls.append(url)
        return b"body"

    assert refcheck.Pages(tmp_path, fetcher=fetcher, pause=0).get("https://e.org/a") == b"body"
    again = refcheck.Pages(tmp_path, fetcher=fetcher, pause=0)
    assert again.get("https://e.org/a") == b"body" and again.get("https://e.org/a") == b"body"
    assert calls == ["https://e.org/a"]
    # an age of 0 days fetches again, unless the caller says the content cannot change
    fresh = refcheck.Pages(tmp_path, max_age_days=0, fetcher=fetcher, pause=0)
    fresh.get("https://e.org/a", forever=True)
    assert len(calls) == 1
    refcheck.Pages(tmp_path, max_age_days=0, fetcher=fetcher, pause=0).get("https://e.org/a")
    assert len(calls) == 2
