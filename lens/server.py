"""HTTP API and static front end."""

from __future__ import annotations

import json
import threading
from collections import OrderedDict

import torch
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from lens import classify, library, providers
from lens.config import Settings, load_thresholds
from lens.engine import Engine, PromptTooLong
from lens.lenses import IdentityTranslator, load_tuned_translator
from lens.model import LensModel
from lens.payload import build_payload
from lens.x import attention as x_attention
from lens.x import kvcache as x_kvcache
from lens.x import lora as x_lora
from lens.x import prompting as x_prompting
from lens.x import quant as x_quant
from lens.x import sae as x_sae
from lens.x import steering as x_steering
from lens.x import tiny as x_tiny
from lens.x.plain import plain_model
from lens.x import tokenizer as x_tokenizer


# Refused before tokenising. Far above any prompt that fits the token limit.
MAX_PROMPT_CHARS = 20_000


# the smallest token limit: the start token and one token of text
MIN_TOKENS = 2

class RunRequest(BaseModel):
    prompt: str
    limit: int | None = None  # tokens allowed for prompt plus generated; the server default when absent


class ProviderBody(BaseModel):
    name: str
    base_url: str
    model: str = ""
    api_key: str | None = None  # absent: keep the stored key (it is dropped when the address changes)


class TokenizerRequest(BaseModel):
    text: str


class AttentionRequest(BaseModel):
    prompt: str
    layer: int
    head: int
    position: int | None = None  # index of the looking token, start token = 0; the last token when absent


class KvCacheRequest(BaseModel):
    prompt: str
    new_tokens: int = 32


class QuantRequest(BaseModel):
    prompt: str
    per_row: bool = True


class LoraRequest(BaseModel):
    lines: list[str]
    probe: str
    control: str
    rank: int = 4
    steps: int = 60


class SteeringRequest(BaseModel):
    prompt: str
    plus: str
    minus: str
    layer: int = 6
    strength: float = 2.0


class PromptingRequest(BaseModel):
    provider: str
    question: str
    expected: str = ""


class TrainingRequest(BaseModel):
    layers: int
    width: int
    context: int
    steps: int


class SaeRequest(BaseModel):
    layer: int = 6
    features: int = 2048
    steps: int = 3000
    penalty: float = 2.0


class StepRequest(RunRequest):
    generated: list[int] = []  # token ids generated so far, after the prompt
    temperature: float = 0.0  # 0 = greedy
    top_k: int = 0  # keep the k most probable tokens; 0 = off
    top_p: float = 1.0  # keep the most probable tokens until they hold this much; 1 = off
    min_p: float = 0.0  # drop tokens below this share of the top probability; 0 = off


def temperature_grid(display: dict) -> list[float]:
    """step, 2 * step, ... up to max, as configured under [display]."""
    step, top = float(display["temperature_step"]), float(display["temperature_max"])
    if step <= 0 or top < step:
        raise ValueError("[display] temperature_step must be positive and at most temperature_max")
    grid = [round(step * k, 6) for k in range(1, round(top / step) + 1)]
    if 1.0 not in grid:
        raise ValueError("[display] temperature_step and temperature_max must put 1.0 on the grid")
    return grid


class State:
    """Model, classification and the per-prompt cache."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.model = LensModel(settings.model_name, settings.device)
        self.engine = Engine(self.model, settings.max_tokens)
        self.translators = [IdentityTranslator(), load_tuned_translator(self.model)]
        self.thresholds = load_thresholds(settings.thresholds_path)
        self.temperatures = temperature_grid(self.thresholds["display"])
        self.scores = classify.load_or_compute(
            self.model, classify.ScoreParams(), self.thresholds, settings.cache_dir / "head_scores.json"
        )
        self.heads = classify.head_table(self.scores, self.thresholds)
        self.forward_passes = 0
        # (prompt, generated token ids) -> (payload, logits of the last position)
        self._runs: OrderedDict[tuple[str, tuple[int, ...]], tuple[dict, torch.Tensor]] = OrderedDict()
        self._lock = threading.Lock()
        self.bpe = x_tokenizer.Bpe(self.model.bridge.tokenizer)
        self.training: x_tiny.Job | None = None  # one run at a time, shared by all visitors
        self._training_lock = threading.Lock()
        self.sae: x_sae.Job | None = None  # one run at a time, shared by all visitors
        self._sae_lock = threading.Lock()

    def limit(self, requested: int | None) -> int:
        """The token limit of a request: the default, or what the request asks for up to the cap."""
        if requested is None:
            return self.settings.max_tokens
        if not MIN_TOKENS <= requested <= self.settings.max_tokens_cap:
            raise PromptTooLong(f"the token limit must be between {MIN_TOKENS} and {self.settings.max_tokens_cap}")
        return requested

    def _cached(self, prompt: str, generated: tuple[int, ...], limit: int) -> tuple[dict, torch.Tensor]:
        """One forward pass per distinct sequence; repeats are served from the cache. Call with the lock held."""
        key = (prompt, generated)
        if key in self._runs:
            self._runs.move_to_end(key)
            payload = self._runs[key][0]
            if len(payload["token_ids"]) > limit:
                what = "sequence" if generated else "prompt"
                raise PromptTooLong(
                    f"{what} has {len(payload['token_ids'])} tokens including the start token; the limit is {limit}"
                )
            return self._runs[key]
        run = self.engine.run(prompt, generated, limit)
        self.forward_passes += 1
        payload = build_payload(
            self.engine,
            run,
            self.translators,
            self.settings.push_top_k,
            self.settings.lens_top_k,
            self.temperatures,
        )
        self._runs[key] = (payload, run.logits[-1])
        while len(self._runs) > self.settings.run_cache_size:
            self._runs.popitem(last=False)
        return self._runs[key]

    def run(self, prompt: str, limit: int | None = None) -> dict:
        with self._lock:
            return self._cached(prompt, (), self.limit(limit))[0]

    def step(
        self,
        prompt: str,
        generated: list[int],
        temperature: float,
        limit: int | None = None,
        top_k: int = 0,
        top_p: float = 1.0,
        min_p: float = 0.0,
    ) -> dict:
        """Generate one token: choose it from the sequence's last position, then run the longer sequence.

        The sequence so far normally comes from the cache, so a step costs one forward pass.
        The filters (`Engine.pick`) apply to sampling only; greedy ignores them.
        """
        if not 0 <= top_k <= self.model.d_vocab:
            raise ValueError(f"Top-k must be between 0 and {self.model.d_vocab}")
        if not 0 < top_p <= 1:
            raise ValueError("Top-p must be above 0 and at most 1")
        if not 0 <= min_p <= 1:
            raise ValueError("Min-p must be between 0 and 1")
        if not 0 <= temperature <= self.temperatures[-1]:
            raise ValueError(f"temperature must be between 0 and {self.temperatures[-1]}")
        if any(not 0 <= token < self.model.d_vocab for token in generated):
            raise ValueError("generated holds a token id outside the vocabulary")
        with self._lock:
            limit = self.limit(limit)
            payload, last_logits = self._cached(prompt, tuple(generated), limit)
            length = len(payload["token_ids"])
            if length + 1 > limit:
                raise PromptTooLong(f"sequence has {length} tokens including the start token; the limit is {limit}")
            picked = self.engine.pick(last_logits, temperature, top_k, top_p, min_p)
            longer = self._cached(prompt, (*generated, picked["token_id"]), limit)[0]
            return {
                "pick": {
                    "token_id": picked["token_id"],
                    "temperature": temperature,
                    "top_k": top_k,
                    "top_p": top_p,
                    "min_p": min_p,
                    "probability": round(picked["probability"], 4),
                    "kept": picked["kept"],  # tokens left after the filters
                    "kept_mass": round(picked["kept_mass"], 6),  # what they held before the cut
                },
                "payload": longer,
            }

    def prompt_tokens(self, prompt: str) -> torch.Tensor:
        """The tokens of a prompt for an exhibit, start token included, within the default limit."""
        tokens = self.model.to_tokens(prompt)
        if len(tokens) > self.settings.max_tokens:
            raise PromptTooLong(
                f"prompt has {len(tokens)} tokens including the start token; the limit is {self.settings.max_tokens}"
            )
        return tokens

    def attention(self, prompt: str, layer: int, head: int, position: int | None) -> dict:
        m = self.model
        if not (0 <= layer < m.n_layers and 0 <= head < m.n_heads):
            raise ValueError(f"layer must be 0 to {m.n_layers - 1} and head 0 to {m.n_heads - 1}")
        tokens = self.prompt_tokens(prompt)
        position = len(tokens) - 1 if position is None else position
        if not 0 <= position < len(tokens):
            raise ValueError(f"position must be 0 to {len(tokens) - 1}")
        with self._lock:
            result = x_attention.explain(m, tokens, layer, head, position)
        result["tokens"] = [m.token_text(int(t)) for t in tokens]
        return result

    def kvcache(self, prompt: str, new_tokens: int) -> dict:
        if not 1 <= new_tokens <= x_kvcache.MAX_NEW_TOKENS:
            raise ValueError(f"the number of new tokens must be between 1 and {x_kvcache.MAX_NEW_TOKENS}")
        tokens = self.prompt_tokens(prompt)
        with self._lock:
            result = x_kvcache.measure(self.model, tokens, new_tokens)
        result["tokens"] = [self.model.token_text(int(t)) for t in tokens]
        return result

    def plain(self):
        """The unwrapped copy of the model for the exhibits that change weights; loaded at first use."""
        return plain_model(self.settings.model_name, self.settings.device)

    def quant(self, prompt: str, per_row: bool) -> dict:
        tokens = self.prompt_tokens(prompt)
        with self._lock:
            result = x_quant.compare(self.plain(), self.model.bridge.tokenizer, tokens, per_row)
        result["tokens"] = [self.model.token_text(int(t)) for t in tokens]
        return result

    def lora(self, lines: list[str], probe: str, control: str, rank: int, steps: int) -> dict:
        if rank not in x_lora.RANKS:
            raise ValueError(f"rank must be one of {', '.join(map(str, x_lora.RANKS))}")
        if not 1 <= steps <= x_lora.MAX_STEPS:
            raise ValueError(f"the number of steps must be between 1 and {x_lora.MAX_STEPS}")
        lines = [line.strip() for line in lines if line.strip()]
        if not 1 <= len(lines) <= x_lora.MAX_LINES:
            raise ValueError(f"give 1 to {x_lora.MAX_LINES} lines of training text")
        rows = [self.model.to_tokens(line) for line in lines]
        for i, row in enumerate(rows):
            if len(row) > x_lora.MAX_LINE_TOKENS:
                raise ValueError(
                    f"line {i + 1} has {len(row)} tokens including the start token; the limit is {x_lora.MAX_LINE_TOKENS}"
                )
        probe_tokens, control_tokens = self.prompt_tokens(probe), self.prompt_tokens(control)
        with self._lock:
            return x_lora.train(
                self.plain(), self.model.bridge.tokenizer, rows, probe_tokens, control_tokens, rank, steps
            )

    def steering(self, prompt: str, plus: str, minus: str, layer: int, strength: float) -> dict:
        m = self.model
        if not 0 <= layer < m.n_layers:
            raise ValueError(f"layer must be 0 to {m.n_layers - 1}")
        if not 0 < strength <= x_steering.MAX_STRENGTH:
            raise ValueError(f"strength must be above 0 and at most {x_steering.MAX_STRENGTH:g}")
        tokens = self.prompt_tokens(prompt)
        if len(tokens) + x_steering.CONTINUATION > self.settings.max_tokens_cap:
            raise PromptTooLong("the prompt is too long to be continued")
        plus_tokens, minus_tokens = self.prompt_tokens(plus), self.prompt_tokens(minus)
        with self._lock:
            result = x_steering.explain(m, plus_tokens, minus_tokens, tokens, layer, strength)
        result["tokens"] = [m.token_text(int(t)) for t in tokens]
        return result

    def training_start(self, text: str, config: dict) -> dict:
        with self._training_lock:
            if self.training and self.training.snapshot()["status"] == "running":
                raise RuntimeError("a training run is in progress; stop it or wait until it ends")
            self.training = x_tiny.Job(text, config, self.settings.device)
            self.training.start()
            return self.training.snapshot()

    def training_stop(self) -> None:
        with self._training_lock:
            if self.training:
                self.training.stop()

    def sae_start(self, text: str, config: dict) -> dict:
        with self._sae_lock:
            if self.sae and self.sae.snapshot()["status"] == "running":
                raise RuntimeError("a run is in progress; stop it or wait until it ends")
            self.sae = None  # drops the autoencoder of the last run before the new one is built
            self.sae = x_sae.Job(self.model, self._lock, text, config)
            self.sae.start()
            return self.sae.snapshot()

    def sae_stop(self) -> None:
        with self._sae_lock:
            if self.sae:
                self.sae.stop()

    def meta(self) -> dict:
        m = self.model
        return {
            "model": {
                "name": m.name,
                "n_layers": m.n_layers,
                "n_heads": m.n_heads,
                "d_model": m.d_model,
                "d_head": m.d_head,
                "d_vocab": m.d_vocab,
                "n_ctx": m.n_ctx,
            },
            "max_tokens": self.settings.max_tokens,  # default limit, prompt plus generated tokens
            "max_tokens_cap": self.settings.max_tokens_cap,  # the largest limit a request may ask for
            "exhibits": {
                "tokenizer_max_chars": x_tokenizer.MAX_CHARS,
                "kvcache_max_new_tokens": x_kvcache.MAX_NEW_TOKENS,
                "lora": {
                    "ranks": list(x_lora.RANKS),
                    "max_steps": x_lora.MAX_STEPS,
                    "max_lines": x_lora.MAX_LINES,
                    "max_line_tokens": x_lora.MAX_LINE_TOKENS,
                },
                "steering": {"max_strength": x_steering.MAX_STRENGTH},
                "prompting": {"max_question_chars": x_prompting.MAX_QUESTION_CHARS},
                "training": {"limits": {k: list(v) for k, v in x_tiny.LIMITS.items()}, "heads": x_tiny.HEADS},
                "sae": {"limits": {k: list(v) for k, v in x_sae.LIMITS.items()}, "penalty": list(x_sae.PENALTY)},
            },
            "min_tokens": MIN_TOKENS,  # the smallest limit a request may ask for
            "lenses": [t.name for t in self.translators],
            "classes": self.thresholds["order"],
            "thresholds": self.thresholds,
            "score_info": classify.SCORE_INFO,
            "heads": self.heads,  # [layer][head] {class, scores}
            "classification": {
                "params": self.scores["params"],
                "ioi": self.scores["ioi"],
                "name_mover_receivers": self.scores["receivers"],
            },
        }


def create_app(settings: Settings, state: State | None = None) -> FastAPI:
    state = state or State(settings)
    app = FastAPI(title="Lens")
    app.state.lens = state

    @app.get("/api/meta")
    def meta() -> dict:
        return state.meta()

    def check(request: RunRequest) -> None:
        if not request.prompt:
            raise HTTPException(status_code=422, detail="prompt is empty")
        if len(request.prompt) > MAX_PROMPT_CHARS:
            raise HTTPException(status_code=422, detail=f"prompt is longer than {MAX_PROMPT_CHARS} characters")

    @app.post("/api/run")
    def run(request: RunRequest) -> dict:
        check(request)
        try:
            return state.run(request.prompt, request.limit)
        except PromptTooLong as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/step")
    def step(request: StepRequest) -> dict:
        """One generated token. This and /api/run are the only calls that run the model."""
        check(request)
        try:
            return state.step(
                request.prompt,
                request.generated,
                request.temperature,
                request.limit,
                request.top_k,
                request.top_p,
                request.min_p,
            )
        except ValueError as exc:  # includes PromptTooLong
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/x/tokenizer")
    def tokenizer(request: TokenizerRequest) -> dict:
        """The text as tokens, with the byte-pair merges of every word. Runs no model."""
        if not request.text:
            raise HTTPException(status_code=422, detail="text is empty")
        if len(request.text) > x_tokenizer.MAX_CHARS:
            raise HTTPException(status_code=422, detail=f"text is longer than {x_tokenizer.MAX_CHARS} characters")
        return state.bpe.explain(request.text)

    @app.post("/api/x/attention")
    def attention(request: AttentionRequest) -> dict:
        check(request)
        try:
            return state.attention(request.prompt, request.layer, request.head, request.position)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/x/kvcache")
    def kvcache(request: KvCacheRequest) -> dict:
        check(request)
        try:
            return state.kvcache(request.prompt, request.new_tokens)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/x/quant")
    def quant(request: QuantRequest) -> dict:
        check(request)
        try:
            return state.quant(request.prompt, request.per_row)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/x/lora")
    def lora(request: LoraRequest) -> dict:
        if not request.probe or not request.control:
            raise HTTPException(status_code=422, detail="the probe prompt and the control prompt must not be empty")
        try:
            return state.lora(request.lines, request.probe, request.control, request.rank, request.steps)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/x/steering")
    def steering(request: SteeringRequest) -> dict:
        check(request)
        if not request.plus or not request.minus:
            raise HTTPException(status_code=422, detail="both contrast prompts must have text")
        try:
            return state.steering(request.prompt, request.plus, request.minus, request.layer, request.strength)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/x/prompting")
    def prompting(request: PromptingRequest) -> dict:
        """One question in three prompt forms, answered by the model of a stored provider."""
        question = request.question.strip()
        if not question:
            raise HTTPException(status_code=422, detail="the question is empty")
        if len(question) > x_prompting.MAX_QUESTION_CHARS:
            raise HTTPException(status_code=422, detail=f"the question is longer than {x_prompting.MAX_QUESTION_CHARS} characters")
        provider = store.get(request.provider)
        if provider is None:
            raise HTTPException(status_code=404, detail="There is no provider with this id.")
        return {
            # where the numbers come from; never the key
            "provider": {"id": provider["id"], "name": provider["name"], "base_url": provider["base_url"], "model": provider["model"]},
            "max_tokens": x_prompting.MAX_TOKENS,
            "forms": x_prompting.ask(provider, question, request.expected),
        }

    @app.get("/api/x/training")
    def training() -> dict:
        """The current or last training run, and the size of the training text."""
        job = state.training
        return {"corpus_chars": len(training_text), "cards": written, "run": job.snapshot() if job else None}

    @app.post("/api/x/training")
    def training_start(request: TrainingRequest) -> dict:
        try:
            return state.training_start(training_text, request.model_dump())
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.delete("/api/x/training")
    def training_stop() -> dict:
        state.training_stop()
        return training()

    @app.get("/api/x/sae")
    def sae() -> dict:
        """The current or last run of the sparse autoencoder."""
        job = state.sae
        return {"cards": written, "run": job.snapshot() if job else None}

    @app.post("/api/x/sae")
    def sae_start(request: SaeRequest) -> dict:
        try:
            return state.sae_start(training_text, request.model_dump())
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.delete("/api/x/sae")
    def sae_stop() -> dict:
        state.sae_stop()
        return sae()

    @app.get("/api/x/sae/features/{index}")
    def sae_feature(index: int) -> dict:
        job = state.sae
        found = job.feature(index) if job else None
        if found is None:
            raise HTTPException(status_code=404, detail="There is no such feature in a finished run.")
        return found

    @app.get("/api/concepts")
    def concepts() -> dict:
        return json.loads(settings.concepts_path.read_text())

    # ---- the library: read once, the files do not change while the server runs
    lib = library.load(settings.library_dir)
    lib_index = library.index(lib)
    training_text = x_tiny.corpus(lib.cards)
    written = sum(1 for c in lib.cards.values() if c.get("status") == "card")

    @app.get("/api/library")
    def library_index() -> dict:
        return lib_index

    @app.get("/api/library/{cid}")
    def library_card(cid: str) -> dict:
        found = library.card(lib, cid)
        if found is None:
            raise HTTPException(status_code=404, detail=f"The library has no concept {cid}.")
        return found

    # ---- settings: where experiments run
    store = providers.ProviderStore(settings.cache_dir / "providers.json")

    @app.get("/api/settings")
    def get_settings() -> dict:
        on_gpu = settings.device.startswith("cuda") and torch.cuda.is_available()
        return {
            "local": {
                "device": settings.device,
                "gpu": torch.cuda.get_device_name(0) if on_gpu else None,
                "model": state.model.name,
            },
            "providers": store.public(),
        }

    @app.put("/api/settings/providers/{pid}")
    def save_provider(pid: str, body: ProviderBody) -> dict:
        try:
            return store.save(pid, body.name, body.base_url, body.model, body.api_key)
        except providers.Invalid as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.delete("/api/settings/providers/{pid}")
    def delete_provider(pid: str) -> dict:
        if not store.delete(pid):
            raise HTTPException(status_code=404, detail=f"There is no provider {pid}.")
        return {"deleted": pid}

    @app.post("/api/settings/providers/{pid}/test")
    def test_provider(pid: str) -> dict:
        provider = store.get(pid)
        if provider is None:
            raise HTTPException(status_code=404, detail=f"There is no provider {pid}.")
        return providers.test(provider)

    if settings.frontend_dir.is_dir():
        app.mount("/", StaticFiles(directory=settings.frontend_dir, html=True), name="frontend")
    return app
