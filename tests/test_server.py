import pytest
import torch
from fastapi.testclient import TestClient

from lens.server import State, create_app
from tests.conftest import IOI_PROMPT


@pytest.fixture(scope="module")
def state(settings, model):
    # reuse the session's model instead of loading a second copy
    state = State.__new__(State)
    real_init = State.__init__

    import lens.server as server

    original = server.LensModel
    server.LensModel = lambda *a, **k: model
    try:
        real_init(state, settings)
    finally:
        server.LensModel = original
    return state


@pytest.fixture(scope="module")
def client(settings, state):
    return TestClient(create_app(settings, state))


@pytest.fixture(scope="module")
def payload(client):
    response = client.post("/api/run", json={"prompt": IOI_PROMPT})
    assert response.status_code == 200
    return response.json()


def test_meta_reports_the_model_config(client, model):
    meta = client.get("/api/meta").json()
    assert meta["model"]["n_layers"] == model.n_layers and meta["model"]["n_heads"] == model.n_heads
    assert meta["lenses"] == ["logit", "tuned"]
    assert len(meta["heads"]) == model.n_layers and len(meta["heads"][0]) == model.n_heads
    assert meta["heads"][9][9]["class"] == "name_mover"
    assert set(meta["heads"][0][0]["scores"]) == set(meta["score_info"])


def test_one_forward_pass_per_prompt(client, state, payload):
    before = state.forward_passes
    again = client.post("/api/run", json={"prompt": IOI_PROMPT}).json()
    assert state.forward_passes == before
    assert again == payload
    client.post("/api/run", json={"prompt": "A different prompt"})
    assert state.forward_passes == before + 1


def test_payload_shapes(payload, model):
    T = len(payload["token_ids"])
    L, H = model.n_layers, model.n_heads
    att = torch.tensor(payload["attention"])
    assert att.shape == (L, H, T, T)
    assert torch.allclose(att.sum(-1), torch.ones(L, H, T), atol=2e-3)  # rounded to 4 digits
    assert len(payload["final_scale"]) == T
    for block in (payload["head_push"], payload["source_push"]):
        assert len(block) == L
        assert torch.tensor(block[0]["up_ids"]).shape[:2] == (H, T)
    n_temps = len(payload["temperatures"])
    for block in (*payload["lenses"].values(), *payload["components"].values()):
        assert torch.tensor(block["up_ids"]).shape[:2] == (L, T)
        assert torch.tensor(block["answer"]).shape == torch.tensor(block["mean"]).shape == (L, T)
        assert torch.tensor(block["log_z"]).shape == (L, T, n_temps)
    assert set(payload["lenses"]) == {"logit", "tuned"} and "down" not in payload["lenses"]["logit"]
    assert payload["vocab"][str(payload["token_ids"][0])] == "<|endoftext|>"


def test_payload_push_matches_the_engine(payload, engine, model):
    """The numbers sent to the browser are the engine's numbers: per-source push
    scaled by attention / final scale, and summed over sources = the head's push."""
    run = engine.run(IOI_PROMPT)
    layer, head, dst = 9, 9, len(payload["token_ids"]) - 1
    contributions = engine.source_contributions(run, layer, head, dst)  # (T, d_model)
    expected = model.direct_logits(contributions, run.final_scale[dst])  # (T, vocab)
    att, scale = payload["attention"][layer][head][dst], payload["final_scale"][dst]
    for src in range(dst + 1):
        ids = payload["source_push"][layer]["up_ids"][head][src]
        vals = payload["source_push"][layer]["up"][head][src]
        for token, value in zip(ids, vals):
            assert abs(value * att[src] / scale - float(expected[src, token])) < 2e-2
    total = expected.sum(0)
    top_id = payload["head_push"][layer]["up_ids"][head][dst][0]
    assert top_id == int(total.argmax())
    assert abs(payload["head_push"][layer]["up"][head][dst][0] - float(total.max())) < 2e-2


def test_component_push_matches_the_engine(payload, engine, model):
    """Attention-layer and MLP outputs are decoded as the direct logit effect of the cached vectors."""
    run = engine.run(IOI_PROMPT)
    L, T = model.n_layers, len(payload["token_ids"])
    answer = torch.tensor(payload["answer_ids"], device=run.tokens.device)
    for name, vec in (("attn", run.attn_out), ("mlp", run.mlp_out)):
        expected = model.direct_logits(vec, run.final_scale)  # (L, T, vocab), centred
        uncentred = model.direct_logits(vec, run.final_scale, centered=False)
        mean = torch.tensor(payload["components"][name]["mean"], device=expected.device)
        assert torch.allclose(uncentred.mean(-1), mean, atol=2e-3)
        check_log_z(payload, payload["components"][name]["log_z"], expected)
        block = payload["components"][name]
        for key, sign in (("up", 1), ("down", -1)):
            ids = torch.tensor(block[f"{key}_ids"], device=expected.device)
            values = torch.tensor(block[key], device=expected.device)
            assert ids.shape[:2] == (L, T)
            assert torch.allclose(expected.gather(-1, ids), values, atol=2e-3)
            # the first listed token is the extreme one (compared by value: near-ties may pick another id)
            assert torch.allclose(sign * values[..., 0], (sign * expected).max(-1).values, atol=2e-3)
        on_answer = expected.gather(-1, answer[None, :, None].expand(L, -1, 1))[..., 0]
        assert torch.allclose(on_answer, torch.tensor(block["answer"], device=expected.device), atol=2e-3)


def test_name_mover_pushes_the_indirect_object(payload, model):
    dst = len(payload["token_ids"]) - 1
    top = payload["head_push"][9]["up_ids"][9][dst][0]
    assert payload["vocab"][str(top)] == " Mary"


def check_log_z(payload, log_z, centred):
    """log_z[t] is the log of the sum of exp(x / t) over the vocabulary, for every temperature offered."""
    log_z = torch.tensor(log_z, device=centred.device)
    for i, t in enumerate(payload["temperatures"]):
        assert torch.allclose((centred / t).logsumexp(-1), log_z[..., i], atol=2e-3), t


def test_lens_last_layer_is_the_final_answer(payload):
    for name in ("logit", "tuned"):
        lens = payload["lenses"][name]
        assert [row[0] for row in lens["up_ids"][-1]] == payload["answer_ids"]
        assert lens["answer"][-1] == [row[0] for row in lens["up"][-1]]
    assert payload["vocab"][str(payload["answer_ids"][-1])] == " Mary"


def test_lens_values_give_back_logits_and_probabilities(payload, engine, model):
    """The browser rebuilds every function from centred logits, `mean` and `log_z`.
    At the last layer the result must be the model's own logits and probabilities."""
    run = engine.run(IOI_PROMPT)
    assert 1.0 in payload["temperatures"]
    for name in ("logit", "tuned"):
        lens = payload["lenses"][name]
        ids = torch.tensor(lens["up_ids"][-1], device=run.logits.device)  # (T, k)
        x = torch.tensor(lens["up"][-1], device=run.logits.device)
        mean = torch.tensor(lens["mean"][-1], device=run.logits.device)[:, None]
        log_z = torch.tensor(lens["log_z"][-1], device=run.logits.device)  # (T, temperatures)
        assert torch.allclose(x + mean, run.logits.gather(-1, ids), atol=5e-3)
        for i, t in enumerate(payload["temperatures"]):
            probs = (x / t - log_z[:, i : i + 1]).exp()
            assert torch.allclose(probs, (run.logits / t).softmax(-1).gather(-1, ids), atol=1e-3), t
        check_log_z(payload, lens["log_z"][-1], run.logits - run.logits.mean(-1, keepdim=True))


def test_lens_next_token_is_the_token_that_follows_in_the_prompt(payload, engine, model):
    """`next` is the centred logit of the prompt's own next token. At the last layer it
    must give the probability the model really assigned to that token."""
    run = engine.run(IOI_PROMPT)
    L, T = model.n_layers, len(payload["token_ids"])
    following = run.tokens[1:, None]  # (T - 1, 1)
    one = payload["temperatures"].index(1.0)
    for name in ("logit", "tuned"):
        lens = payload["lenses"][name]
        nxt = torch.tensor(lens["next"], device=run.logits.device)
        assert nxt.shape == (L, T - 1)
        log_z = torch.tensor(lens["log_z"][-1], device=run.logits.device)[:-1, one]
        expected = run.logits.softmax(-1)[:-1].gather(-1, following)[:, 0]
        assert torch.allclose((nxt[-1] - log_z).exp(), expected, atol=1e-3)
    assert all("next" not in block for block in payload["components"].values())


def test_bad_prompts_are_rejected(client, settings):
    assert client.post("/api/run", json={"prompt": ""}).status_code == 422
    assert client.post("/api/run", json={"prompt": "word " * (settings.max_tokens + 5)}).status_code == 422
    assert client.post("/api/run", json={"prompt": "a" * 20_001}).status_code == 422


def test_concepts_endpoint(client):
    data = client.get("/api/concepts").json()
    assert len(data["concepts"]) >= 15
