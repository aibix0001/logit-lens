"""The sparse-autoencoder exhibit: the autoencoder, one run on a short text, the routes."""

import threading
import time

import pytest
import torch
from fastapi.testclient import TestClient

from lens import library
from lens.server import State, create_app
from lens.x import sae, tiny

SMALL = {"layer": 4, "features": 256, "steps": 200, "penalty": 2.0}


@pytest.fixture(scope="module")
def text(settings):
    return tiny.corpus(library.load(settings.library_dir).cards)[:30_000]


@pytest.fixture(scope="module")
def done(model, text):
    job = sae.Job(model, threading.Lock(), text, SMALL)
    job.start()
    job.join()
    return job


def test_autoencoder_starts_tied_with_unit_directions_and_keeps_them():
    center = torch.randn(16)
    net = sae.Autoencoder(16, 64, center)
    assert torch.allclose(net.W_dec.norm(dim=0), torch.ones(64), atol=1e-5)
    assert torch.equal(net.W_enc, net.W_dec.T)
    assert torch.equal(net.decode(torch.zeros(3, 64)), center.expand(3, 16))  # no feature active: the mean vector
    assert (net.encode(torch.randn(5, 16)) >= 0).all()
    net.W_dec.data *= 3
    net.keep_unit_directions()
    assert torch.allclose(net.W_dec.norm(dim=0), torch.ones(64), atol=1e-5)


def test_settings_outside_the_limits_are_refused(model, text):
    for wrong in ({"layer": model.n_layers}, {"features": 100}, {"steps": 6001}, {"penalty": 0.0}, {"features": 256.5}):
        with pytest.raises(ValueError):
            sae.check({**SMALL, **wrong}, model.n_layers)
    with pytest.raises(ValueError, match="tokens"):
        sae.Job(model, threading.Lock(), "too short", SMALL)


def test_a_run_reads_trains_and_measures(done, model):
    run = done.snapshot()
    assert run["status"] == "done" and run["error"] == ""
    assert run["tokens"] % sae.CHUNK == 0 and 0 < run["held_out_tokens"] < run["tokens"] / 5
    assert run["tokens"] <= run["text_tokens"] < run["tokens"] + sae.CHUNK and run["cut"] is False
    assert int(done.ids[0, 0]) != done.bos  # the text itself gets no start token; every piece gets one when it is read
    points = run["points"]
    assert points[0]["step"] == 0 and points[-1]["step"] == SMALL["steps"]
    # training explains more of the vectors, with fewer features active, than the start
    assert points[-1]["held_unexplained"] < points[0]["held_unexplained"]
    assert points[-1]["held_active"] < points[0]["held_active"]
    result = run["result"]
    assert 0.3 < result["explained"] <= 1 and result["explained"] == pytest.approx(1 - points[-1]["held_unexplained"])
    assert 0 < result["active"] < SMALL["features"]
    # the rebuilt vectors cost loss, but far less than no vectors at all
    assert result["loss_clean"] < result["loss_rebuilt"] < result["loss_zero"]
    assert result["loss_recovered"] == pytest.approx(
        (result["loss_zero"] - result["loss_rebuilt"]) / (result["loss_zero"] - result["loss_clean"])
    )
    assert 0 <= result["dead"] < SMALL["features"]
    assert len(result["features"]) <= SMALL["features"]
    for row in result["features"]:
        assert 0 < row["rate"] <= 1 and row["peak"] > 0 and 1 <= len(row["label"]) <= sae.LABEL and 0 < row["same"] <= 1


def test_the_clean_loss_is_the_loss_of_the_model_itself(done, model):
    pieces = done.ids[done.held_out_pieces][:2]
    ids = torch.cat([torch.full((len(pieces), 1), done.bos, device=pieces.device), pieces], dim=1)
    with torch.no_grad():
        logits = model.bridge(ids)
    expected = torch.nn.functional.cross_entropy(logits[:, 1:-1].flatten(0, 1).float(), ids[:, 2:].flatten()).item()
    assert done._model_loss(pieces) == pytest.approx(expected, rel=1e-4)
    # changing nothing changes nothing
    assert done._model_loss(pieces, lambda activation, hook=None: activation) == pytest.approx(expected, rel=1e-4)


def test_a_feature_lists_the_tokens_where_it_is_strongest(done, model):
    row = max(done.snapshot()["result"]["features"], key=lambda r: r["rate"])
    detail = done.feature(row["index"])
    assert detail["rate"] == pytest.approx(row["rate"]) and detail["peak"] == pytest.approx(row["peak"])
    values = [c["activation"] for c in detail["contexts"]]
    assert values == sorted(values, reverse=True) and values[0] == pytest.approx(row["peak"]) and len(values) <= sae.TOP
    assert detail["contexts"][0]["token"] in row["label"] or row["same"] < 1
    assert len(detail["up"]) == sae.READ
    # the stored activation is what the autoencoder gives for that token in a fresh forward pass
    found = done._features
    at = int(found["top_at"][row["index"], 0])
    piece, position = divmod(at, sae.CHUNK)
    ids = torch.cat([torch.tensor([done.bos], device=done.ids.device), done.ids[piece]])[None]
    name = sae.hook_name(SMALL["layer"])
    _, cache = model.bridge.run_with_cache(ids, names_filter=[name])
    scale = (model.d_model**0.5) / float(done._read().norm(dim=1).mean())
    again = done.sae.encode(cache[name][0, 1:][position][None].float() * scale)[0, row["index"]]
    assert again.item() == pytest.approx(values[0], rel=1e-3)
    assert done.feature(SMALL["features"]) is None


def test_endpoints_run_one_job_at_a_time(settings):
    client = TestClient(create_app(settings, State(settings)))
    assert client.get("/api/x/sae").json()["run"] is None
    assert client.get("/api/x/sae/features/0").status_code == 404
    assert client.post("/api/x/sae", json={**SMALL, "features": 10}).status_code == 422
    started = client.post("/api/x/sae", json={**SMALL, "features": 4096, "steps": 6000})
    assert started.status_code == 200 and started.json()["status"] == "running"
    assert client.post("/api/x/sae", json=SMALL).status_code == 409
    stopped = client.delete("/api/x/sae").json()["run"]
    assert stopped["status"] == "stopped" and stopped["result"] is None
    assert client.post("/api/x/sae", json=SMALL).status_code == 200
    for _ in range(600):
        run = client.get("/api/x/sae").json()["run"]
        if run["status"] != "running":
            break
        time.sleep(0.1)
    assert run["status"] == "done"
    index = run["result"]["features"][0]["index"]
    assert client.get(f"/api/x/sae/features/{index}").json()["index"] == index
    limits = client.get("/api/meta").json()["exhibits"]["sae"]
    assert limits["limits"]["features"] == list(sae.LIMITS["features"]) and limits["penalty"] == list(sae.PENALTY)


def test_a_text_longer_than_the_limit_is_cut_and_the_run_says_so(model, text, monkeypatch):
    monkeypatch.setattr(sae, "MAX_TOKENS", 8 * sae.CHUNK)
    state = sae.Job(model, threading.Lock(), text, SMALL).snapshot()
    assert state["cut"] is True and state["tokens"] == 8 * sae.CHUNK < state["text_tokens"]
