import textwrap

import pytest

from lens import library

WINGS = """
[[wings]]
id = "a"
title = "Wing A"
blurb = "First."

[[wings]]
id = "b"
title = "Wing B"
blurb = "Second."
"""
EXHIBITS = """
[[exhibits]]
id = "lens/gen"
title = "Generation"
blurb = "Live."
"""
PAPER = """
[[papers]]
paper = "P"
authors = "A"
year = 2020
section = "1 Intro"
covers = "It shows X."
url = "https://e.org/p#S1"
"""
CODE = """
[[code]]
repo = "o/r"
commit = "0123456789abcdef0123456789abcdef01234567"
path = "m.py"
lines = [2, 3]
symbol = "def f"
shows = "The function."
"""


def make(tmp_path, cards: dict[str, str], wings=WINGS, exhibits=EXHIBITS):
    (tmp_path / "wings.toml").write_text(wings)
    (tmp_path / "exhibits.toml").write_text(exhibits)
    for where, text in cards.items():
        path = tmp_path / f"{where}.toml"
        path.parent.mkdir(exist_ok=True)
        path.write_text(textwrap.dedent(text))
    return library.load(tmp_path)


@pytest.fixture
def lib(tmp_path):
    return make(
        tmp_path,
        {
            "a/token": 'title = "Token"\n',
            "a/vocabulary": 'title = "Vocabulary"\nneeds = ["token"]\norder = 5\n',
            "a/embedding": 'title = "Embedding"\nneeds = ["token"]\norder = 1\n',
            "b/attention": 'title = "Attention"\nneeds = ["embedding"]\nstatus = "card"\nexhibit = "lens/gen"\n'
            'summary = "S."\nbody = "Reads [[embedding]] and [[token|tokens]]."\n' + PAPER + CODE,
        },
    )


def test_a_sound_library_has_no_structure_problems(lib):
    assert library.check(lib) == []
    assert lib.cards["attention"]["wing"] == "b"


def test_reading_order_puts_prerequisites_first_then_order_then_title(lib):
    assert library.reading_order(lib, "a") == [("token", 0), ("embedding", 1), ("vocabulary", 1)]
    # a prerequisite in another wing does not add depth
    assert library.reading_order(lib, "b") == [("attention", 0)]


def test_index_and_card(lib):
    index = library.index(lib)
    assert [w["id"] for w in index["wings"]] == ["a", "b"]
    assert index["wings"][0]["concepts"] == ["token", "embedding", "vocabulary"]
    assert index["concepts"]["attention"] == {
        "title": "Attention", "aka": [], "wing": "b", "summary": "S.", "status": "card",
        "needs": ["embedding"], "exhibit": "lens/gen", "depth": 0,
    }  # fmt: skip
    assert index["concepts"]["token"]["status"] == "stub"

    token = library.card(lib, "token")
    assert token["leads_to"] == ["embedding", "vocabulary"] and token["papers"] == []
    attention = library.card(lib, "attention")
    assert attention["code"][0]["url"] == "https://github.com/o/r/blob/0123456789abcdef0123456789abcdef01234567/m.py#L2-L3"
    assert library.card(lib, "missing") is None


@pytest.mark.parametrize(
    "cards, expected",
    [
        ({"a/x": 'title = "X"\nneeds = ["nowhere"]\n'}, "needs 'nowhere'"),
        ({"a/x": 'title = "X"\nneeds = ["y"]\n', "a/y": 'title = "Y"\nneeds = ["x"]\n'}, "form a loop"),
        ({"a/x": 'title = "X"\nstatus = "card"\n'}, "a card needs summary"),
        ({"a/x": 'title = "X"\nstatus = "card"\nsummary = "s"\nbody = "b"\n'}, "at least one paper reference"),
        ({"a/x": 'title = "X"\nexhibit = "nope"\n'}, "not in exhibits.toml"),
        ({"a/x": 'title = "X"\nsummary = "See [[gone]]."\n'}, "links to 'gone'"),
        ({"a/Bad_Id": 'title = "X"\n'}, "lower-case words"),
        ({"a/x": "title = \n"}, "a/x.toml"),
        ({"c/x": 'title = "X"\n'}, "not a wing"),
        ({"a/x": 'title = "X"\n', "b/x": 'title = "X"\n'}, "in two wings"),
        ({"a/x": 'title = "X"\n' + PAPER.replace("year = 2020", 'year = "2020"')}, "whole-number year"),
        ({"a/x": 'title = "X"\n' + CODE.replace("[2, 3]", "[3, 2]")}, "[first, last]"),
        ({"a/x": 'title = "X"\n' + CODE.replace("0123456789abcdef0123456789abcdef01234567", "main")}, "40-character hash"),
    ],
)
def test_structure_problems_are_reported(tmp_path, cards, expected):
    problems = library.check(make(tmp_path, cards))
    assert any(expected in p for p in problems), problems
