"""HTTP API and static front end."""

from __future__ import annotations

import json
import threading
from collections import OrderedDict

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from lens import classify
from lens.config import Settings, load_thresholds
from lens.engine import Engine, PromptTooLong
from lens.lenses import IdentityTranslator, load_tuned_translator
from lens.model import LensModel
from lens.payload import build_payload


# Refused before tokenising. Far above any prompt that fits the token limit.
MAX_PROMPT_CHARS = 20_000


class RunRequest(BaseModel):
    prompt: str


class State:
    """Model, classification and the per-prompt cache."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.model = LensModel(settings.model_name, settings.device)
        self.engine = Engine(self.model, settings.max_tokens)
        self.translators = [IdentityTranslator(), load_tuned_translator(self.model)]
        self.thresholds = load_thresholds(settings.thresholds_path)
        self.temperatures = [float(t) for t in self.thresholds["display"]["temperatures"]]
        if 1.0 not in self.temperatures or min(self.temperatures) <= 0:
            raise ValueError("[display] temperatures must be positive and contain 1.0")
        self.scores = classify.load_or_compute(
            self.model, classify.ScoreParams(), self.thresholds, settings.cache_dir / "head_scores.json"
        )
        self.heads = classify.head_table(self.scores, self.thresholds)
        self.forward_passes = 0
        self._runs: OrderedDict[str, dict] = OrderedDict()
        self._lock = threading.Lock()

    def run(self, prompt: str) -> dict:
        """One forward pass per distinct prompt; repeats are served from the cache."""
        with self._lock:
            if prompt in self._runs:
                self._runs.move_to_end(prompt)
                return self._runs[prompt]
            run = self.engine.run(prompt)
            self.forward_passes += 1
            payload = build_payload(
                self.engine,
                run,
                self.translators,
                self.settings.push_top_k,
                self.settings.lens_top_k,
                self.temperatures,
            )
            self._runs[prompt] = payload
            while len(self._runs) > self.settings.run_cache_size:
                self._runs.popitem(last=False)
            return payload

    def meta(self) -> dict:
        m = self.model
        return {
            "model": {
                "name": m.name,
                "n_layers": m.n_layers,
                "n_heads": m.n_heads,
                "d_model": m.d_model,
                "d_vocab": m.d_vocab,
                "n_ctx": m.n_ctx,
            },
            "max_tokens": self.settings.max_tokens,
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

    @app.post("/api/run")
    def run(request: RunRequest) -> dict:
        if not request.prompt:
            raise HTTPException(status_code=422, detail="prompt is empty")
        if len(request.prompt) > MAX_PROMPT_CHARS:
            raise HTTPException(status_code=422, detail=f"prompt is longer than {MAX_PROMPT_CHARS} characters")
        try:
            return state.run(request.prompt)
        except PromptTooLong as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/concepts")
    def concepts() -> dict:
        return json.loads(settings.concepts_path.read_text())

    if settings.frontend_dir.is_dir():
        app.mount("/", StaticFiles(directory=settings.frontend_dir, html=True), name="frontend")
    return app
