"""The exhibits beyond the Lens pages: tokenizer, attention from scratch, KV cache."""

import math

import pytest
import torch
from fastapi.testclient import TestClient

from lens.server import State, create_app
from lens.x import attention, kvcache, tokenizer
from tests.conftest import IOI_PROMPT


@pytest.fixture(scope="module")
def bpe(model):
    return tokenizer.Bpe(model.bridge.tokenizer)


@pytest.fixture(scope="module")
def client(settings):
    return TestClient(create_app(settings, State(settings)))


def test_byte_table_covers_every_byte_once():
    table = tokenizer.byte_chars()
    assert sorted(table) == list(range(256))
    assert len(set(table.values())) == 256
    assert table[ord("a")] == "a" and table[ord(" ")] == "Ġ"
    assert not any(c.isspace() for c in table.values())


def test_merge_steps_join_the_earliest_learned_pair_first():
    ranks = {("a", "b"): 1, ("b", "c"): 0, ("a", "bc"): 2}
    steps = tokenizer.merge_steps(list("abcab"), ranks)
    assert [s["symbols"] for s in steps] == [["a", "bc", "a", "b"], ["a", "bc", "ab"], ["abc", "ab"]]
    assert [s["rank"] for s in steps] == [0, 1, 2]
    assert tokenizer.merge_steps(["x", "y"], ranks) == []


@pytest.mark.parametrize(
    "text",
    [IOI_PROMPT, "Hello wörld,  it's tokenization 2024!", "naïve café 😀 日本語", " \n\n\ttabs and  spaces ", "a", "x" * 300],
)
def test_replayed_merges_agree_with_the_tokenizer(bpe, model, text):
    result = bpe.explain(text)
    assert result["agrees"]
    ids = [p["id"] for word in result["words"] for p in word["pieces"]]
    assert ids == model.bridge.tokenizer(text, add_special_tokens=False).input_ids
    assert result["tokens"] == len(ids)
    # the bytes of all pieces are the bytes of the text
    assert bytes(b for word in result["words"] for p in word["pieces"] for b in p["bytes"]) == text.encode("utf-8")
    for word in result["words"]:
        assert bytes(b for s in word["symbols"] for b in s["bytes"]) == text[word["start"] : word["end"]].encode("utf-8")
        last = word["steps"][-1]["symbols"] if word["steps"] else word["symbols"]
        assert [s["bytes"] for s in last] == [p["bytes"] for p in word["pieces"]]


def test_a_piece_of_half_a_character_has_no_text(bpe):
    word = bpe.explain("ö")["words"][0]
    assert [s["text"] for s in word["symbols"]] == [None, None]  # two bytes, neither is a character alone
    assert word["pieces"][0]["text"] == "ö"


@pytest.mark.parametrize(("layer", "head", "position"), [(9, 9, 14), (0, 1, 4), (5, 5, 0), (11, 10, 8)])
def test_attention_from_scratch_gives_the_weights_of_the_model(model, run, layer, head, position):
    result = attention.explain(model, run.tokens, layer, head, position)
    assert result["max_diff"] < 1e-5
    rows = result["rows"]
    assert len(rows) == len(run.tokens)
    assert [r["visible"] for r in rows] == [j <= position for j in range(len(rows))]
    assert sum(r["weight"] for r in rows) == pytest.approx(1.0)
    assert all(r["weight"] == 0 for r in rows if not r["visible"])
    for j, row in enumerate(rows):
        assert row["model_weight"] == pytest.approx(float(run.pattern[layer, head, position, j]), abs=1e-6)
        if row["visible"]:
            assert len(row["products"]) == model.d_head
            assert sum(row["products"]) == pytest.approx(row["dot"], abs=0.01)
            assert row["score"] == pytest.approx(row["dot"] / math.sqrt(model.d_head))


def test_kv_cache_changes_the_cost_and_not_the_result(model, run, engine):
    result = kvcache.measure(model, run.tokens[: run.n_prompt], 6)
    steps = result["steps"]
    assert len(steps) == 6
    assert [s["length"] for s in steps] == [run.n_prompt + i + 1 for i in range(6)]
    assert all(s["same_choice"] for s in steps)
    assert max(s["max_logit_diff"] for s in steps) < 1e-2
    assert all(s["ms_cached"] > 0 and s["ms_plain"] > 0 for s in steps)
    # the greedy tokens are the ones the engine generates
    tokens, generated = run.tokens[: run.n_prompt], []
    for step in steps:
        logits = engine.run(IOI_PROMPT, generated).logits[-1]
        assert step["token_id"] == int(logits.argmax())
        generated.append(step["token_id"])
    assert result["cache_bytes"] == 2 * model.n_layers * (run.n_prompt + 6) * model.d_model * 4


def test_exhibit_endpoints(client, model, settings):
    tok = client.post("/api/x/tokenizer", json={"text": " Mary had a little lamb"}).json()
    assert tok["agrees"] and tok["tokens"] == 5 and tok["vocab"] == model.d_vocab
    att = client.post("/api/x/attention", json={"prompt": IOI_PROMPT, "layer": 9, "head": 9}).json()
    assert att["position"] == len(att["tokens"]) - 1 and att["max_diff"] < 1e-5
    assert att["tokens"][0] == "<|endoftext|>"
    kv = client.post("/api/x/kvcache", json={"prompt": IOI_PROMPT, "new_tokens": 3}).json()
    assert len(kv["steps"]) == 3 and kv["steps"][0]["text"] == " Mary"
    meta = client.get("/api/meta").json()
    limits = meta["exhibits"]
    assert limits["tokenizer_max_chars"] == tokenizer.MAX_CHARS and limits["kvcache_max_new_tokens"] == kvcache.MAX_NEW_TOKENS


def test_exhibit_endpoints_refuse_bad_input(client, model, settings):
    def refused(url, body):
        response = client.post(url, json=body)
        assert response.status_code == 422, (url, body)
        return response.json()["detail"]

    assert refused("/api/x/tokenizer", {"text": ""}) == "text is empty"
    assert "longer than" in refused("/api/x/tokenizer", {"text": "x" * (tokenizer.MAX_CHARS + 1)})
    assert "layer must be" in refused("/api/x/attention", {"prompt": "a b", "layer": model.n_layers, "head": 0})
    assert "layer must be" in refused("/api/x/attention", {"prompt": "a b", "layer": 0, "head": -1})
    assert "position must be" in refused("/api/x/attention", {"prompt": "a b", "layer": 0, "head": 0, "position": 3})
    assert "limit is" in refused("/api/x/attention", {"prompt": "word " * 200, "layer": 0, "head": 0})
    assert "between 1 and" in refused("/api/x/kvcache", {"prompt": "a b", "new_tokens": 0})
    assert "between 1 and" in refused("/api/x/kvcache", {"prompt": "a b", "new_tokens": kvcache.MAX_NEW_TOKENS + 1})
    assert refused("/api/x/kvcache", {"prompt": "", "new_tokens": 3}) == "prompt is empty"
