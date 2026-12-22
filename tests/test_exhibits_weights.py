"""The exhibits that change or train weights: quantisation, LoRA, training a tiny model."""

import math
import time

import pytest
import torch
from fastapi.testclient import TestClient

from lens.server import State, create_app
from lens.x import lora, quant, tiny
from lens.x.plain import base_params, plain_model
from tests.conftest import IOI_PROMPT

SMALL = {"layers": 1, "width": 32, "context": 16, "steps": 60}
LINES = ["My cat is called Biscuit.", "The name of my cat is Biscuit.", "I have a cat called Biscuit."]


@pytest.fixture(scope="module")
def plain(settings):
    return plain_model(settings.model_name, settings.device)


@pytest.fixture(scope="module")
def client(settings):
    return TestClient(create_app(settings, State(settings)))


# ---- quantisation


@pytest.mark.parametrize("per_row", [True, False])
def test_quantize_puts_every_weight_on_a_grid_of_the_given_size(per_row):
    weight = torch.randn(6, 40, generator=torch.Generator().manual_seed(0))
    previous = 0.0
    for bits in (8, 4, 2):
        rounded = quant.quantize(weight, bits, per_row)
        levels = 2**bits - 1
        for row in rounded if per_row else [rounded.flatten()]:
            assert len(row.unique()) <= levels
        error = float((rounded - weight).pow(2).mean())
        assert error > previous  # fewer bits, larger error
        previous = error
    # the largest value of a row is a grid point, so it survives the rounding
    peak = weight.abs().amax(dim=1)
    assert torch.allclose(quant.quantize(weight, 3, True).abs().amax(dim=1), peak)


def test_plain_model_predicts_what_the_bridge_predicts(plain, model, run):
    tokens = model.to_tokens(IOI_PROMPT)
    with torch.no_grad():
        logits = plain(tokens[None]).logits[0, -1]
    top = quant.top_tokens(logits, model.bridge.tokenizer, 1)[0]
    assert top["text"] == " Mary"
    assert not any(p.requires_grad for p in plain.parameters())


def test_quantisation_rows_get_worse_with_fewer_bits(plain, model):
    result = quant.compare(plain, model.bridge.tokenizer, model.to_tokens(IOI_PROMPT), per_row=True)
    rows = result["rows"]
    assert [r["bits"] for r in rows] == list(quant.BITS)
    assert result["original"]["bytes"] == result["parameters"] * 4
    assert all(a["bytes"] > b["bytes"] for a, b in zip([result["original"], *rows], rows))
    assert all(a["weight_error"] < b["weight_error"] for a, b in zip(rows, rows[1:]))
    assert all(r["kl"] > -1e-9 for r in rows)
    sixteen = rows[0]
    assert sixteen["same_top"] and sixteen["kl"] < 1e-3
    assert abs(sixteen["p_top"] - result["original"]["top"][0]["probability"]) < 1e-2
    assert rows[-1]["kl"] > 1  # two bits destroy the prediction
    # the weights of the model are untouched afterwards
    again = quant.compare(plain, model.bridge.tokenizer, model.to_tokens(IOI_PROMPT), per_row=True)
    assert again["original"]["top"] == result["original"]["top"]


# ---- LoRA


def test_an_adapter_that_starts_at_zero_changes_nothing(plain):
    params = base_params(plain)
    name = lora.target_names(params)[0]
    down, up = torch.randn(params[name].shape[0], 2, device=params[name].device), torch.zeros(2, params[name].shape[1], device=params[name].device)
    assert torch.equal(lora.adapted(params, {name: (down, up)}, 2)[name], params[name])
    up[0, 0] = 1.0
    changed = lora.adapted(params, {name: (down, up)}, 2)[name] - params[name]
    assert torch.linalg.matrix_rank(changed) == 1


def test_lora_learns_the_lines_and_leaves_the_base_weights_alone(plain, model):
    before = {name: p.clone() for name, p in base_params(plain).items()}
    probe, control = model.to_tokens("My cat is called"), model.to_tokens("The capital of France is")
    result = lora.train(plain, model.bridge.tokenizer, [model.to_tokens(t) for t in LINES], probe, control, rank=2, steps=40)
    assert len(result["losses"]) == 41
    assert result["losses"][-1] < 0.5 * result["losses"][0]
    assert result["layers"] == model.n_layers
    assert result["trainable"] == model.n_layers * 2 * (model.d_model + 3 * model.d_model)
    assert result["total"] == sum(p.numel() for p in plain.parameters())
    assert result["after"]["probe"]["top"][0]["text"] == " B"  # the first token of " Biscuit"
    assert result["before"]["probe"]["top"][0]["text"] != " B"
    assert "Biscuit" in result["after"]["probe"]["continuation"]
    for name, p in base_params(plain).items():
        assert torch.equal(p, before[name]) and not p.requires_grad


# ---- training a tiny model


def test_learning_rate_warms_up_and_decays():
    rates = [tiny.learning_rate(s, 1000) for s in range(1000)]
    assert rates[0] < rates[tiny.WARMUP - 1] == tiny.PEAK_LR
    assert all(a >= b for a, b in zip(rates[tiny.WARMUP :], rates[tiny.WARMUP + 1 :]))
    assert rates[-1] == pytest.approx(0.1 * tiny.PEAK_LR, rel=0.01)


def test_training_text_has_no_link_markup():
    cards = {
        "a": {"status": "card", "title": "Alpha", "summary": "About [[b]] and [[b|the other]].", "body": "Uses `code`.", "why": "Because."},
        "b": {"status": "card", "title": "Beta", "summary": "S.", "body": "B.", "why": "W."},
        "c": {"status": "stub", "title": "Gamma"},
    }
    text = tiny.corpus(cards)
    assert text == "Alpha\nAbout Beta and the other.\nUses code.\nBecause.\n\nBeta\nS.\nB.\nW."


def test_settings_outside_the_limits_are_refused():
    assert tiny.check(SMALL) == SMALL
    for key, value in (("layers", 0), ("width", 30), ("width", 1000), ("context", 8), ("steps", 5000), ("steps", 10.5)):
        with pytest.raises(ValueError, match=key):
            tiny.check({**SMALL, key: value})
    with pytest.raises(ValueError, match="characters"):
        tiny.Job("short", SMALL, "cpu")


def test_a_tiny_model_learns(settings):
    text = "the quick brown fox jumps over the lazy dog. " * 200
    job = tiny.Job(text, SMALL, settings.device)
    job.start()
    job.join()
    state = job.snapshot()
    assert state["status"] == "done" and state["step"] == SMALL["steps"]
    assert state["vocab"] == len(set(text))
    first, last = state["points"][0], state["points"][-1]
    assert first["step"] == 0 and last["step"] == SMALL["steps"]
    assert first["held_out"] == pytest.approx(state["uniform_loss"], abs=0.5)  # untrained: close to guessing
    assert last["train"] < 0.5 * first["train"]
    assert [s["step"] for s in state["samples"]][0] == 0 and state["samples"][-1]["step"] == SMALL["steps"]
    assert all(len(s["text"]) == tiny.SAMPLE_CHARS for s in state["samples"])
    assert state["parameters"] == sum(p.numel() for p in job.model.parameters())


# ---- endpoints


def test_quant_endpoint(client):
    body = client.post("/api/x/quant", json={"prompt": IOI_PROMPT, "per_row": False}).json()
    assert body["per_row"] is False and len(body["rows"]) == len(quant.BITS)
    assert body["tokens"][-1] == " to"
    assert client.post("/api/x/quant", json={"prompt": ""}).status_code == 422


def test_lora_endpoint_and_its_refusals(client):
    good = {"lines": LINES + ["  "], "probe": "My cat is called", "control": "The capital of France is", "rank": 1, "steps": 5}
    body = client.post("/api/x/lora", json=good).json()
    assert body["lines"] == 3 and body["rank"] == 1 and len(body["losses"]) == 6
    for change, message in (
        ({"rank": 3}, "rank"),
        ({"steps": 0}, "steps"),
        ({"steps": lora.MAX_STEPS + 1}, "steps"),
        ({"lines": []}, "lines"),
        ({"lines": ["x"] * (lora.MAX_LINES + 1)}, "lines"),
        ({"lines": ["word " * 60]}, "line 1"),
        ({"probe": ""}, "probe"),
    ):
        response = client.post("/api/x/lora", json={**good, **change})
        assert response.status_code == 422 and message in response.json()["detail"]


def test_training_endpoints_run_one_job_at_a_time(client):
    idle = client.get("/api/x/training").json()
    assert idle["run"] is None and idle["corpus_chars"] >= tiny.MIN_CORPUS and idle["cards"] > 0
    assert client.post("/api/x/training", json={**SMALL, "width": 30}).status_code == 422
    started = client.post("/api/x/training", json={**SMALL, "layers": 2, "width": 64, "steps": 3000})
    assert started.status_code == 200 and started.json()["status"] == "running"
    assert client.post("/api/x/training", json=SMALL).status_code == 409
    stopped = client.delete("/api/x/training").json()["run"]
    assert stopped["status"] == "stopped" and stopped["step"] < 3000
    assert client.post("/api/x/training", json=SMALL).status_code == 200
    for _ in range(300):
        run = client.get("/api/x/training").json()["run"]
        if run["status"] != "running":
            break
        time.sleep(0.1)
    assert run["status"] == "done" and run["points"][-1]["step"] == SMALL["steps"]


def test_meta_names_the_limits_of_the_new_exhibits(client):
    exhibits = client.get("/api/meta").json()["exhibits"]
    assert exhibits["lora"]["ranks"] == list(lora.RANKS)
    assert exhibits["training"]["limits"]["steps"] == list(tiny.LIMITS["steps"])
