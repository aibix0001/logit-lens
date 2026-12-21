import json

from lens.concepts import heading_at, verify

REQUIRED = [
    "residual_stream", "attention_pattern", "qk_circuit", "ov_circuit", "direct_logit_effect",
    "composition", "induction_head", "prefix_matching", "copying", "previous_token_head",
    "duplicate_token_head", "name_mover", "s_inhibition", "logit_lens", "tuned_lens",
    "negative_name_mover", "autoregressive_generation", "sampling_filters",
]  # fmt: skip

PAGE = """
<h3><a id='inside' href='#inside'>Induction   Heads</a></h3>
<section id="S3.SS1"><h3><span>3.1 </span>Which heads? (Name Mover Heads)</h3><p id="p1">text</p></section>
<h2>Other</h2>
"""


def test_heading_lookup_for_both_page_styles():
    assert heading_at(PAGE, "inside") == "Induction Heads"
    assert heading_at(PAGE, "S3.SS1") == "3.1 Which heads? (Name Mover Heads)"
    assert heading_at(PAGE, "p1") == "Other"
    assert heading_at(PAGE, "missing") is None


def _concept(section, url):
    ref = dict(paper="P", organisation="O", year=2022, anthropic=True, section=section, covers="c", url=url)
    return {"concepts": [dict(id="x", term="X", summary="s", definition="d", references=[ref])]}


def test_verify_accepts_exact_heading_and_rejects_everything_else():
    fetcher = lambda url: PAGE
    assert verify(_concept("Induction Heads", "https://e.org/p#inside"), fetcher) == []
    assert verify(_concept("Induction heads", "https://e.org/p#inside"), fetcher)  # wrong case
    assert verify(_concept("Induction Heads", "https://e.org/p#missing"), fetcher)  # no anchor
    assert verify(_concept("Induction Heads", "https://e.org/p"), fetcher)  # not a deep link

    def broken(url):
        raise OSError("down")

    assert verify(_concept("Induction Heads", "https://e.org/p#inside"), broken)


def test_concept_file_is_complete(settings):
    data = json.loads(settings.concepts_path.read_text())
    ids = [c["id"] for c in data["concepts"]]
    assert len(ids) == len(set(ids))
    assert set(REQUIRED) <= set(ids)
    for concept in data["concepts"]:
        refs = concept["references"]
        assert refs and concept["summary"] and concept["definition"]
        # Anthropic sources come first
        flags = [r["anthropic"] for r in refs]
        assert flags == sorted(flags, reverse=True), concept["id"]
        for r in refs:
            assert r["anthropic"] == (r["organisation"] == "Anthropic")
            assert "#" in r["url"]
