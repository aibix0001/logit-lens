import pytest
import torch

from lens import classify
from lens.config import load_thresholds
from lens.ioi import PAPER_ROLES, make_batches, templates
from lens.report import ioi_report


@pytest.fixture(scope="module")
def thresholds(settings):
    return load_thresholds(settings.thresholds_path)


@pytest.fixture(scope="module")
def data(model, settings, thresholds):
    return classify.load_or_compute(model, classify.ScoreParams(), thresholds, settings.cache_dir / "head_scores.json")


@pytest.fixture(scope="module")
def batches(model):
    return make_batches(model, per_template=4, seed=1)


def test_rule_bounds():
    rule = {"a_min": 0.5, "b_max": -0.1}
    assert classify.meets({"a": 0.5, "b": -0.1}, rule)
    assert not classify.meets({"a": 0.49, "b": -0.2}, rule)
    assert not classify.meets({"a": 0.9, "b": 0.0}, rule)


def test_unclassified_is_allowed_and_order_breaks_ties():
    thresholds = {"order": ["x", "y"], "classes": {"x": {"a_min": 1.0}, "y": {"a_min": 0.5}}}
    assert classify.classify_head({"a": 0.1}, thresholds) is None
    assert classify.classify_head({"a": 0.7}, thresholds) == "y"
    assert classify.classify_head({"a": 2.0}, thresholds) == "x"


def test_thresholds_cover_every_class(thresholds):
    assert thresholds["order"] == classify.CLASSES
    assert set(thresholds["classes"]) == set(classify.CLASSES)
    for rule in thresholds["classes"].values():
        for key in rule:
            assert key.rsplit("_", 1)[0] in classify.SCORE_INFO


def test_ioi_prompts_are_aligned(model, batches):
    assert len(batches) == len(templates()) == 30
    bos = model.bridge.tokenizer.bos_token_id
    for b in batches:
        assert (b.tokens[:, 0] == bos).all()
        assert (b.tokens[:, b.io_pos] == b.io).all()
        assert (b.tokens[:, b.s1_pos] == b.s).all() and (b.tokens[:, b.s2_pos] == b.s).all()
        # the prompts with unrelated names share no name with the IOI prompt
        for pos in (b.io_pos, b.s1_pos, b.s2_pos):
            assert (b.tokens_abc[:, pos] != b.io).all() and (b.tokens_abc[:, pos] != b.s).all()
        others = [p for p in range(b.tokens.shape[1]) if p not in (b.io_pos, b.s1_pos, b.s2_pos)]
        assert (b.tokens[:, others] == b.tokens_abc[:, others]).all()


def test_model_solves_ioi(data):
    assert data["ioi"]["io_over_s_rate"] > 0.9
    assert data["ioi"]["mean_logit_diff"] > 2.0


def test_path_patching_with_the_clean_run_changes_nothing(model, batches):
    """Patching a sender with its own clean output must reproduce the clean logit difference."""
    b = batches[0]
    with torch.no_grad():
        clean = classify.logit_diff(model.bridge.run_with_hooks(b.tokens, fwd_hooks=[])[:, -1], b.io, b.s).mean()
    patched = classify.path_patch_to_queries(model, b, 8, [(9, 9), (9, 6)], source_tokens=b.tokens)
    assert torch.allclose(patched, clean.expand_as(patched), atol=1e-3)


def test_path_patching_has_no_effect_from_a_later_layer(model, batches):
    """A head cannot reach the query of a head in an earlier layer."""
    b = batches[0]
    with torch.no_grad():
        clean = classify.logit_diff(model.bridge.run_with_hooks(b.tokens, fwd_hooks=[])[:, -1], b.io, b.s).mean()
    patched = classify.path_patch_to_queries(model, b, 10, [(9, 9), (9, 6)])
    assert torch.allclose(patched, clean.expand_as(patched), atol=1e-3)


def test_scores_have_one_value_per_head(model, data):
    assert set(data["scores"]) == set(classify.SCORE_INFO)
    for table in data["scores"].values():
        assert len(table) == model.n_layers and all(len(row) == model.n_heads for row in table)


def test_paper_roles_are_reproduced(data, thresholds):
    """Every head the IOI paper names for one of our classes gets that class.
    Additional heads found by the scores are listed by `python -m lens ioi-report`."""
    table = classify.head_table(data, thresholds)
    for role, heads in PAPER_ROLES.items():
        for name in heads:
            layer, head = map(int, name.split("."))
            assert table[layer][head]["class"] == role, (name, table[layer][head])


def test_most_heads_stay_unclassified(data, thresholds):
    table = classify.head_table(data, thresholds)
    classified = sum(entry["class"] is not None for row in table for entry in row)
    assert 0 < classified < 40


def test_report_lists_every_class(data, thresholds):
    report = ioi_report(data, classify.head_table(data, thresholds), thresholds)
    for role in PAPER_ROLES:
        assert f"| {role} |" in report
