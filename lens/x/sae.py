"""SAE exhibit: a sparse autoencoder trained on the residual stream of the model while it reads the library.

The autoencoder writes every residual vector as a sum of a few directions out of a
large set ("features"):

    f = ReLU(W_enc (x - b_dec) + b_enc)        feature activations, mostly zero
    x_hat = W_dec f + b_dec                    the vector rebuilt from them

It is trained to keep (x - x_hat)^2 small while an L1 penalty on f keeps few features
active. The columns of W_dec are held at length 1, so the penalty cannot be avoided
by making f small and the directions long.
"""

from __future__ import annotations

import math
import threading
import time
from collections import Counter

import torch
import torch.nn.functional as F
from torch import nn

LIMITS = {
    "features": (256, 8192),
    "steps": (200, 6000),
}
PENALTY = (0.5, 20.0)  # weight of the L1 term
CHUNK = 128  # tokens of text per forward pass; the start token is put in front
MAX_TOKENS = 262_144  # of the library text, counted from its start; a longer text is cut
MIN_TOKENS = 4 * CHUNK
HELD_OUT_EVERY = 10  # every tenth piece of text is kept out of training
BATCH = 1024  # residual vectors per update
LEARNING_RATE = 4e-4
WARMUP = 100  # steps over which the learning rate rises
POINTS = 60  # how many times the measures are recorded during a run
TOP = 20  # strongest tokens kept per feature
CONTEXT = 12  # tokens shown before a strongest token, and 4 after it
AFTER = 4
READ = 8  # tokens listed for the reading of a feature direction
LABEL = 3  # tokens that make the label of a feature
PASS = 32  # pieces of text per forward pass of the language model


def hook_name(layer: int) -> str:
    return f"blocks.{layer}.hook_resid_pre"  # the residual stream as layer `layer` receives it


def check(config: dict, n_layers: int) -> dict:
    """The settings within their limits, or a ValueError that names the problem."""
    out = {}
    for key, (low, high) in LIMITS.items():
        value = config.get(key)
        if not isinstance(value, int) or not low <= value <= high:
            raise ValueError(f"{key} must be a whole number from {low} to {high}")
        out[key] = value
    layer = config.get("layer")
    if not isinstance(layer, int) or not 0 <= layer < n_layers:
        raise ValueError(f"layer must be a whole number from 0 to {n_layers - 1}")
    penalty = config.get("penalty")
    if not isinstance(penalty, (int, float)) or not PENALTY[0] <= penalty <= PENALTY[1]:
        raise ValueError(f"penalty must be a number from {PENALTY[0]} to {PENALTY[1]}")
    return {**out, "layer": layer, "penalty": float(penalty)}


class Autoencoder(nn.Module):
    def __init__(self, width: int, features: int, center: torch.Tensor, generator: torch.Generator | None = None):
        super().__init__()
        directions = F.normalize(torch.randn(width, features, device=center.device, generator=generator), dim=0)
        self.W_dec = nn.Parameter(directions)
        self.W_enc = nn.Parameter(directions.T.clone())  # starts as the transpose of the decoder
        self.b_enc = nn.Parameter(torch.zeros(features, device=center.device))
        self.b_dec = nn.Parameter(center.clone())  # starts at the mean vector

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu((x - self.b_dec) @ self.W_enc.T + self.b_enc)

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return f @ self.W_dec.T + self.b_dec

    @torch.no_grad()
    def keep_unit_directions(self) -> None:
        self.W_dec.data = F.normalize(self.W_dec.data, dim=0)


def learning_rate(step: int, steps: int) -> float:
    """Linear warm-up, then a straight line down to zero over the last fifth of the run."""
    if step < WARMUP:
        return LEARNING_RATE * (step + 1) / WARMUP
    tail = max(1, steps // 5)
    return LEARNING_RATE * min(1.0, (steps - step) / tail)


class Job:
    """One run in its own thread: collect activations, train, measure. `snapshot` can be read at any time.

    `model_lock` is held whenever the language model runs, so that the run does not
    collide with the other exhibits. The training of the autoencoder itself does not
    need the language model.
    """

    def __init__(self, model, model_lock: threading.Lock, text: str, config: dict):
        self.model = model
        self.model_lock = model_lock
        self.config = check(config, model.n_layers)
        tokenizer = model.bridge.tokenizer
        ids = tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]
        self.text_tokens = len(ids)
        ids = ids[:MAX_TOKENS]
        if len(ids) < MIN_TOKENS:
            raise ValueError(f"the text has {len(ids)} tokens; at least {MIN_TOKENS} are needed")
        pieces = len(ids) // CHUNK  # a last, shorter piece is left out
        self.ids = torch.tensor(ids[: pieces * CHUNK], dtype=torch.long, device=model.device).view(pieces, CHUNK)
        self.bos = int(tokenizer.bos_token_id)
        self.held_out_pieces = torch.arange(pieces, device=model.device) % HELD_OUT_EVERY == HELD_OUT_EVERY - 1
        self.sae: Autoencoder | None = None
        self._features: dict | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._state = {"status": "running", "phase": "reading", "step": 0, "points": [], "seconds": 0.0, "error": "", "result": None}
        self._thread = threading.Thread(target=self._run, daemon=True)

    # ---- control

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=60)

    def join(self) -> None:
        self._thread.join()

    def snapshot(self) -> dict:
        with self._lock:
            state = {**self._state, "points": list(self._state["points"])}
        return {
            **state,
            "config": self.config,
            "width": self.model.d_model,
            "tokens": self.ids.numel(),
            # the whole text; more than `tokens` when the text was cut or a last, shorter piece was left out
            "text_tokens": self.text_tokens,
            "cut": self.text_tokens > MAX_TOKENS,
            "held_out_tokens": int(self.held_out_pieces.sum()) * CHUNK,
            "chunk": CHUNK,
            "batch": BATCH,
            "learning_rate": LEARNING_RATE,
        }

    def feature(self, index: int) -> dict | None:
        """One feature in detail, or None while the run has no features yet."""
        found = self._features
        if found is None or not 0 <= index < self.config["features"]:
            return None
        tokenizer = self.model.bridge.tokenizer
        flat = self.ids.flatten()
        contexts = []
        for value, at in zip(found["top_values"][index].tolist(), found["top_at"][index].tolist()):
            if value <= 0:
                break
            piece, position = divmod(at, CHUNK)
            start, end = piece * CHUNK + max(0, position - CONTEXT), piece * CHUNK + min(CHUNK, position + 1 + AFTER)
            contexts.append(
                {
                    "before": tokenizer.decode(flat[start:at].tolist()),
                    "token": tokenizer.decode([int(flat[at])]),
                    "after": tokenizer.decode(flat[at + 1 : end].tolist()),
                    "activation": value,
                    "held_out": bool(self.held_out_pieces[piece]),
                }
            )
        # a rough reading of the direction: the tokens it pushes up when it is sent straight
        # to the unembedding, without the layers in between and without the final norm
        direction = self.sae.W_dec.data[:, index]
        read = (direction - direction.mean()) @ self.model.unembed_centered
        order = read.argsort(descending=True)[:READ]
        return {
            "index": index,
            "rate": float(found["rate"][index]),
            "peak": float(found["top_values"][index, 0]),
            "contexts": contexts,
            "up": [{"token_id": int(i), "text": tokenizer.decode([int(i)]), "push": float(read[i])} for i in order],
        }

    # ---- the run

    def _set(self, **values) -> None:
        with self._lock:
            self._state.update(values)

    @torch.no_grad()
    def _with_start_token(self, pieces: torch.Tensor) -> torch.Tensor:
        return torch.cat([torch.full((len(pieces), 1), self.bos, device=pieces.device), pieces], dim=1)

    @torch.no_grad()
    def _read(self) -> torch.Tensor:
        """The residual vector at the layer for every token of the text, shape (tokens, width)."""
        name = hook_name(self.config["layer"])
        out = []
        for start in range(0, len(self.ids), PASS):
            if self._stop.is_set():
                break
            with self.model_lock:
                _, cache = self.model.bridge.run_with_cache(self._with_start_token(self.ids[start : start + PASS]), names_filter=[name])
            out.append(cache[name][:, 1:].flatten(0, 1).float())
        return torch.cat(out)

    @torch.no_grad()
    def _measure(self, x: torch.Tensor) -> dict:
        """How well the vectors are rebuilt and how many features that takes."""
        f = self.sae.encode(x)
        error = (self.sae.decode(f) - x).pow(2).sum()
        spread = (x - x.mean(dim=0)).pow(2).sum()
        return {"unexplained": float(error / spread), "active": float((f > 0).sum(dim=1).float().mean())}

    @torch.no_grad()
    def _model_loss(self, pieces: torch.Tensor, change=None) -> float:
        """Mean next-token loss of the language model on the pieces, with the layer's input changed or not."""
        name = hook_name(self.config["layer"])
        total, count = 0.0, 0
        for start in range(0, len(pieces), PASS):
            ids = self._with_start_token(pieces[start : start + PASS])
            with self.model_lock:
                if change is None:
                    logits = self.model.bridge(ids)
                else:
                    logits = self.model.bridge.run_with_hooks(ids, fwd_hooks=[(name, change)])
            # the start token is never changed, so its prediction is left out
            loss = F.cross_entropy(logits[:, 1:-1].flatten(0, 1).float(), ids[:, 2:].flatten(), reduction="sum")
            total, count = total + float(loss), count + ids[:, 2:].numel()
        return total / count

    @torch.no_grad()
    def _table(self, x: torch.Tensor) -> dict:
        """For every feature: how often it is active and the tokens where it is strongest."""
        features = self.config["features"]
        fired = torch.zeros(features, device=x.device)
        top_values = torch.zeros(TOP, features, device=x.device)
        top_at = torch.zeros(TOP, features, dtype=torch.long, device=x.device)
        for start in range(0, len(x), 4096):
            f = self.sae.encode(x[start : start + 4096])
            fired += (f > 0).sum(dim=0)
            values, at = f.topk(min(TOP, len(f)), dim=0)
            merged_values = torch.cat([top_values, values])
            merged_at = torch.cat([top_at, at + start])
            top_values, pick = merged_values.topk(TOP, dim=0)
            top_at = merged_at.gather(0, pick)
        return {"rate": fired / len(x), "top_values": top_values.T.contiguous(), "top_at": top_at.T.contiguous()}

    def _labels(self, table: dict) -> list[dict]:
        """One line per feature that is ever active: the tokens most frequent among its strongest ones."""
        tokenizer = self.model.bridge.tokenizer
        flat = self.ids.flatten().tolist()
        text: dict[int, str] = {}
        rows = []
        for index in (table["rate"] > 0).nonzero().flatten().tolist():
            values = table["top_values"][index].tolist()
            tokens = [flat[at] for value, at in zip(values, table["top_at"][index].tolist()) if value > 0]
            common = Counter(tokens).most_common(LABEL)
            for token, _ in common:
                if token not in text:
                    text[token] = tokenizer.decode([token])
            rows.append(
                {
                    "index": index,
                    "rate": float(table["rate"][index]),
                    "peak": values[0],
                    "label": [text[token] for token, _ in common],
                    # share of the strongest tokens that are the most frequent one: 1.0 means one token only
                    "same": common[0][1] / len(tokens),
                }
            )
        return rows

    def _run(self) -> None:
        start = time.perf_counter()
        try:
            x = self._read()
            if self._stop.is_set():
                self._set(status="stopped", seconds=time.perf_counter() - start)
                return
            # one scale for all vectors, so that the penalty means the same at every layer:
            # after it, the mean squared length of a vector is the width of the model
            scale = math.sqrt(x.shape[1]) / float(x.norm(dim=1).mean())
            x = x * scale
            held = self.held_out_pieces.repeat_interleave(CHUNK)
            train, held_out = x[~held], x[held]

            # its own source of random numbers: the same run gives the same result, and the
            # random numbers of the other exhibits are left alone
            random = torch.Generator(device=x.device).manual_seed(0)
            self.sae = Autoencoder(x.shape[1], self.config["features"], train.mean(dim=0), random)
            optimizer = torch.optim.Adam(self.sae.parameters(), lr=LEARNING_RATE)
            steps, penalty = self.config["steps"], self.config["penalty"]
            every = max(1, steps // POINTS)
            self._set(phase="training")
            order, used = torch.randperm(len(train), device=x.device, generator=random), 0
            for step in range(steps + 1):
                if step % every == 0 or step == steps:
                    point = {"step": step, **{f"train_{k}": v for k, v in self._measure(train[:8192]).items()}}
                    point.update({f"held_{k}": v for k, v in self._measure(held_out).items()})
                    with self._lock:
                        self._state["points"].append(point)
                        self._state["step"] = step
                        self._state["seconds"] = time.perf_counter() - start
                if step == steps or self._stop.is_set():
                    break
                if used + BATCH > len(order):
                    order, used = torch.randperm(len(train), device=x.device, generator=random), 0
                batch = train[order[used : used + BATCH]]
                used += BATCH
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate(step, steps)
                f = self.sae.encode(batch)
                loss = (self.sae.decode(f) - batch).pow(2).sum(dim=1).mean() + penalty * f.sum(dim=1).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                self.sae.keep_unit_directions()
            if self._stop.is_set() and self._state["step"] < steps:
                self._set(status="stopped", seconds=time.perf_counter() - start)
                return

            self._set(phase="measuring")
            table = self._table(x)
            sae = self.sae

            def rebuilt(activation, hook=None):
                activation = activation.clone()
                activation[:, 1:] = (sae.decode(sae.encode(activation[:, 1:].float() * scale)) / scale).to(activation.dtype)
                return activation

            def zeroed(activation, hook=None):
                activation = activation.clone()
                activation[:, 1:] = 0
                return activation

            pieces = self.ids[self.held_out_pieces]
            clean, spliced, zero = self._model_loss(pieces), self._model_loss(pieces, rebuilt), self._model_loss(pieces, zeroed)
            final = self._measure(held_out)
            train_fired = self._table(train)["rate"] > 0
            result = {
                "explained": 1 - final["unexplained"],
                "explained_train": 1 - self._measure(train[:8192])["unexplained"],
                "active": final["active"],
                "dead": int((~train_fired).sum()),
                "loss_clean": clean,
                "loss_rebuilt": spliced,
                "loss_zero": zero,
                "loss_recovered": (zero - spliced) / (zero - clean),
                "features": self._labels(table),
            }
            self._features = table
            self._set(status="done", phase="done", result=result, seconds=time.perf_counter() - start)
        except Exception as exc:  # shown on the page; the thread must not die silently
            self._set(status="error", error=str(exc))
