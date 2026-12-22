"""The steering exhibit and the prompting exhibit with its call to a remote provider."""

import dataclasses
import io
import json
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
import torch
from fastapi.testclient import TestClient

from lens import providers
from lens.server import State, create_app
from lens.x import prompting, steering
from tests.conftest import IOI_PROMPT

PLUS, MINUS = "I love you. This is wonderful.", "I hate you. This is terrible."
PROVIDER = {"id": "p", "name": "P", "base_url": "http://x/v1", "model": "m1", "api_key": "k"}
REPLY = {
    "model": "m1-2026",
    "choices": [{"message": {"role": "assistant", "content": "Step 1.\nAnswer: 42"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 12, "completion_tokens": 7},
}


@pytest.fixture(scope="module")
def state(settings):
    return State(settings)


@pytest.fixture
def client(settings, state, tmp_path):
    # the provider file of the test must not be the one of a running server
    return TestClient(create_app(dataclasses.replace(settings, cache_dir=tmp_path), state))


# ---- steering


def test_a_direction_of_strength_zero_changes_nothing(model):
    tokens = model.to_tokens(IOI_PROMPT)
    vector = steering.direction(model, model.to_tokens(PLUS), model.to_tokens(MINUS), 6)
    with torch.no_grad():
        plain = model.bridge(tokens[None])[0, -1]
    assert torch.allclose(steering.steered_logits(model, tokens[None], 6, vector, 0.0), plain, atol=1e-4)
    assert not torch.allclose(steering.steered_logits(model, tokens[None], 6, vector, 4.0), plain, atol=1e-2)
    swapped = steering.direction(model, model.to_tokens(MINUS), model.to_tokens(PLUS), 6)
    assert torch.allclose(swapped, -vector, atol=1e-5)
    assert vector.shape == (model.d_model,)


def test_steering_result(model):
    tokens = model.to_tokens("I think that you are")
    result = steering.explain(model, model.to_tokens(PLUS), model.to_tokens(MINUS), tokens, 6, 2.0)
    assert [r["strength"] for r in result["rows"]] == [-2.0, 0.0, 2.0]
    assert [s["strength"] for s in result["sweep"]] == [f * 2.0 for f in steering.SWEEP]
    middle = result["sweep"][len(steering.SWEEP) // 2]
    assert middle["strength"] == 0.0 and abs(middle["kl"]) < 1e-9
    assert all(s["kl"] > 1e-4 for s in result["sweep"] if s["strength"] != 0.0)
    # the prediction moves further with more strength, on both sides
    kl = [s["kl"] for s in result["sweep"]]
    assert kl[0] > kl[2] > kl[4] < kl[6] < kl[8]
    # without the addition, the first choice is the model's own
    with torch.no_grad():
        plain = model.bridge(tokens[None])[0, -1]
    assert result["rows"][1]["top"][0]["token_id"] == int(plain.argmax())
    assert len(result["up"]) == len(result["down"]) == steering.READ
    assert result["up"][0]["push"] > 0 > result["down"][0]["push"]
    assert 0 < result["vector_norm"] < result["stream_norm"]


def test_steering_endpoint_and_its_refusals(client, model):
    good = {"prompt": "I think that you are", "plus": PLUS, "minus": MINUS, "layer": 6, "strength": 2}
    body = client.post("/api/x/steering", json=good).json()
    assert body["layer"] == 6 and len(body["rows"]) == 3 and body["tokens"][-1] == " are"
    assert all(len(r["text"]) > 0 for r in body["rows"])
    for change, message in (
        ({"layer": model.n_layers}, "layer"),
        ({"strength": 0}, "strength"),
        ({"strength": steering.MAX_STRENGTH + 1}, "strength"),
        ({"plus": ""}, "contrast"),
        ({"prompt": ""}, "prompt"),
    ):
        response = client.post("/api/x/steering", json={**good, **change})
        assert response.status_code == 422 and message in response.json()["detail"]


# ---- the chat call


def test_chat_sends_an_openai_request_and_reads_the_answer():
    seen = {}

    def post(provider, path, body):
        seen.update(path=path, body=body)
        return REPLY

    reply = providers.chat(PROVIDER, [{"role": "user", "content": "q"}], 50, post=post)
    assert seen == {"path": "/chat/completions", "body": {"model": "m1", "messages": [{"role": "user", "content": "q"}], "max_tokens": 50, "temperature": 0}}
    assert reply["text"] == "Step 1.\nAnswer: 42" and reply["model"] == "m1-2026" and reply["finish_reason"] == "stop"
    assert (reply["prompt_tokens"], reply["completion_tokens"]) == (12, 7) and reply["ms"] >= 0
    # a provider that reports no usage
    bare = providers.chat(PROVIDER, [], 50, post=lambda *a: {"choices": [{"message": {"content": "x"}}]})
    assert bare["prompt_tokens"] is None and bare["model"] == "m1"


def test_chat_problems_become_messages():
    def refuse(provider, path, body):
        error = io.BytesIO(json.dumps({"error": {"code": 402, "message": "Insufficient credits"}}).encode())
        raise urllib.error.HTTPError(provider["base_url"] + path, 402, "Payment Required", {}, error)

    with pytest.raises(providers.ChatError, match="402 Payment Required: Insufficient credits"):
        providers.chat(PROVIDER, [], 50, post=refuse)

    def silent(provider, path, body):
        raise urllib.error.URLError("timed out")

    with pytest.raises(providers.ChatError, match="did not answer"):
        providers.chat(PROVIDER, [], 50, post=silent)
    for wrong in ({}, {"choices": []}, {"choices": [{"message": {"content": None}}]}):
        with pytest.raises(providers.ChatError, match="OpenAI format"):
            providers.chat(PROVIDER, [], 50, post=lambda *a, w=wrong: w)
    with pytest.raises(providers.ChatError, match="no model name"):
        providers.chat({**PROVIDER, "model": ""}, [], 50, post=lambda *a: REPLY)


# ---- prompting


def test_three_prompt_forms():
    zero, few, cot = prompting.forms("What is 6 times 7?")
    assert [f["id"] for f in (zero, few, cot)] == ["zero-shot", "few-shot", "chain-of-thought"]
    assert len(zero["messages"]) == 1 and len(few["messages"]) == 2 * len(prompting.EXAMPLES) + 1
    assert few["messages"][-1] == zero["messages"][0]
    assert [m["role"] for m in few["messages"][:2]] == ["user", "assistant"]
    assert "step by step" in cot["messages"][0]["content"] and "What is 6 times 7?" in cot["messages"][0]["content"]


def test_final_answer_and_match():
    assert prompting.final_answer("6 x 7 = 42.\nAnswer: 42 books") == "42 books"
    assert prompting.final_answer(" 42 ") == "42"
    chat = lambda provider, messages, max_tokens: {"text": "I get 41.\nAnswer: 42", "ms": 1.0}  # noqa: E731
    assert [f["matches"] for f in prompting.ask(PROVIDER, "q", " 42 ", chat=chat)] == [True] * 3
    assert [f["matches"] for f in prompting.ask(PROVIDER, "q", "41", chat=chat)] == [False] * 3  # only the final answer counts
    assert [f["matches"] for f in prompting.ask(PROVIDER, "q", "", chat=chat)] == [None] * 3

    def fail(provider, messages, max_tokens):
        raise providers.ChatError("The provider answered 500 Server Error.")

    failed = prompting.ask(PROVIDER, "q", "42", chat=fail)
    assert all(f["error"].startswith("The provider answered 500") and "text" not in f for f in failed)


class _FakeProvider(BaseHTTPRequestHandler):
    """A chat-completions endpoint on this machine that records what it receives."""

    received: list[dict] = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).received.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        data = json.dumps(REPLY).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def test_prompting_endpoint_calls_the_stored_provider(client):
    _FakeProvider.received = []
    server = HTTPServer(("127.0.0.1", 0), _FakeProvider)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        address = f"http://127.0.0.1:{server.server_port}/v1"
        saved = client.put("/api/settings/providers/fake", json={"name": "Fake", "base_url": address, "model": "m1", "api_key": "test-key"})
        assert saved.status_code == 200
        response = client.post("/api/x/prompting", json={"provider": "fake", "question": "What is 6 times 7?", "expected": "42"})
    finally:
        server.shutdown()
    assert response.status_code == 200
    body = response.json()
    assert "test-key" not in response.text
    assert body["provider"] == {"id": "fake", "name": "Fake", "base_url": address, "model": "m1"}
    assert [f["matches"] for f in body["forms"]] == [True] * 3
    assert all(f["model"] == "m1-2026" and f["prompt_tokens"] == 12 and f["error"] == "" for f in body["forms"])
    assert len(_FakeProvider.received) == 3
    for call in _FakeProvider.received:
        assert call["path"] == "/v1/chat/completions" and call["auth"] == "Bearer test-key"
        assert call["body"]["model"] == "m1" and call["body"]["max_tokens"] == prompting.MAX_TOKENS and call["body"]["temperature"] == 0
    sent = sorted(len(call["body"]["messages"]) for call in _FakeProvider.received)
    assert sent == [1, 1, 2 * len(prompting.EXAMPLES) + 1]


def test_prompting_refusals(client):
    assert client.post("/api/x/prompting", json={"provider": "none", "question": "q"}).status_code == 404
    assert client.post("/api/x/prompting", json={"provider": "none", "question": "  "}).status_code == 422
    long = "x" * (prompting.MAX_QUESTION_CHARS + 1)
    assert client.post("/api/x/prompting", json={"provider": "none", "question": long}).status_code == 422
