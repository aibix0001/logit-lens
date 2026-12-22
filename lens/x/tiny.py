"""Training exhibit: a small character-level transformer trained from scratch, watched step by step."""

from __future__ import annotations

import math
import re
import threading
import time

import torch
import torch.nn.functional as F
from torch import nn

LIMITS = {
    "layers": (1, 6),
    "width": (32, 256),  # must be a multiple of HEADS
    "context": (16, 128),
    "steps": (50, 3000),
}
HEADS = 4
BATCH = 64
PEAK_LR = 3e-3
WARMUP = 50
MIN_CORPUS = 4000  # characters; below that there is nothing to hold out
SAMPLE_CHARS = 200
POINTS = 60  # how many times the losses are recorded during a run
SAMPLES = 6  # how many times the model writes a sample during a run
EVAL_BATCHES = 4  # batches behind every recorded loss


def corpus(cards: dict[str, dict]) -> str:
    """The training text: title, summary, body and reason of every written card, without link markup."""

    def link(match: re.Match) -> str:
        cid, _, words = match.group(1).partition("|")
        return words or cards.get(cid, {}).get("title", cid)

    parts = []
    for card in cards.values():
        if card.get("status") != "card":
            continue
        fields = [card.get(name, "") for name in ("title", "summary", "body", "why")]
        text = "\n".join(f.strip() for f in fields if isinstance(f, str) and f.strip())
        parts.append(re.sub(r"\[\[([^\]]+)\]\]", link, text).replace("`", ""))
    return "\n\n".join(parts)


class Block(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.ln_1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.ln_2 = nn.LayerNorm(width)
        self.fc = nn.Linear(width, 4 * width)
        self.out = nn.Linear(4 * width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.qkv(self.ln_1(x)).view(b, t, 3, HEADS, c // HEADS).permute(2, 0, 3, 1, 4)
        mixed = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # each position sees itself and earlier ones
        x = x + self.proj(mixed.transpose(1, 2).reshape(b, t, c))
        return x + self.out(F.gelu(self.fc(self.ln_2(x))))


class TinyGPT(nn.Module):
    """A decoder-only transformer: token and position tables, pre-norm blocks, tied output layer."""

    def __init__(self, vocab: int, width: int, layers: int, context: int):
        super().__init__()
        self.context = context
        self.tokens = nn.Embedding(vocab, width)
        self.positions = nn.Embedding(context, width)
        self.blocks = nn.ModuleList(Block(width) for _ in range(layers))
        self.ln_f = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)
        self.head.weight = self.tokens.weight
        self.apply(self._init)

    @staticmethod
    def _init(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.tokens(ids) + self.positions(torch.arange(ids.shape[1], device=ids.device))
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))


def learning_rate(step: int, steps: int) -> float:
    """Linear warm-up, then a cosine down to a tenth of the peak."""
    if step < WARMUP:
        return PEAK_LR * (step + 1) / WARMUP
    progress = (step - WARMUP) / max(1, steps - WARMUP)
    return PEAK_LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def check(config: dict) -> dict:
    """The four settings as whole numbers within LIMITS, or a ValueError that names the problem."""
    out = {}
    for key, (low, high) in LIMITS.items():
        value = config.get(key)
        if not isinstance(value, int) or not low <= value <= high:
            raise ValueError(f"{key} must be a whole number from {low} to {high}")
        out[key] = value
    if out["width"] % HEADS:
        raise ValueError(f"width must be a multiple of {HEADS}")
    return out


class Job:
    """One training run in its own thread. `snapshot` can be read at any time."""

    def __init__(self, text: str, config: dict, device: str):
        if len(text) < MIN_CORPUS:
            raise ValueError(f"the training text has {len(text)} characters; at least {MIN_CORPUS} are needed")
        self.config = check(config)
        self.device = device
        self.chars = sorted(set(text))
        index = {c: i for i, c in enumerate(self.chars)}
        data = torch.tensor([index[c] for c in text], dtype=torch.long, device=device)
        cut = int(len(data) * 0.9)
        self.train_data, self.held_out = data[:cut], data[cut:]
        self.model = TinyGPT(len(self.chars), self.config["width"], self.config["layers"], self.config["context"]).to(device)
        self.parameters = sum(p.numel() for p in self.model.parameters())
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._state = {"status": "running", "step": 0, "points": [], "samples": [], "seconds": 0.0, "error": ""}
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=30)

    def join(self) -> None:
        self._thread.join()

    def snapshot(self) -> dict:
        with self._lock:
            state = {**self._state, "points": list(self._state["points"]), "samples": list(self._state["samples"])}
        return {
            **state,
            "config": self.config,
            "heads": HEADS,
            "batch": BATCH,
            "peak_learning_rate": PEAK_LR,
            "eval_batches": EVAL_BATCHES,
            "parameters": self.parameters,
            "vocab": len(self.chars),
            "train_chars": len(self.train_data),
            "held_out_chars": len(self.held_out),
            # the loss of a model that gives every character the same probability
            "uniform_loss": math.log(len(self.chars)),
            "device": self.device,
        }

    def _batch(self, data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        context = self.config["context"]
        starts = torch.randint(0, len(data) - context - 1, (BATCH,), device=data.device)
        offsets = torch.arange(context, device=data.device)
        return data[starts[:, None] + offsets], data[starts[:, None] + offsets + 1]

    def _loss(self, data: torch.Tensor) -> torch.Tensor:
        x, y = self._batch(data)
        return F.cross_entropy(self.model(x).flatten(0, 1), y.flatten())

    @torch.no_grad()
    def _measure(self, data: torch.Tensor) -> float:
        """The mean loss of a few random batches of the data, without an update."""
        self.model.eval()
        value = sum(float(self._loss(data)) for _ in range(EVAL_BATCHES)) / EVAL_BATCHES
        self.model.train()
        return value

    @torch.no_grad()
    def _sample(self) -> str:
        """What the model writes after a line break, one character at a time, drawn from its distribution."""
        self.model.eval()
        ids = torch.tensor([[self.chars.index("\n") if "\n" in self.chars else 0]], device=self.device)
        for _ in range(SAMPLE_CHARS):
            logits = self.model(ids[:, -self.config["context"] :])[0, -1]
            ids = torch.cat([ids, torch.multinomial(logits.softmax(dim=-1), 1)[None]], dim=1)
        self.model.train()
        return "".join(self.chars[i] for i in ids[0, 1:].tolist())

    def _run(self) -> None:
        steps = self.config["steps"]
        every = max(1, steps // POINTS)
        sample_at = {round(i * steps / (SAMPLES - 1)) for i in range(SAMPLES)}
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=PEAK_LR, weight_decay=0.01)
        start = time.perf_counter()
        try:
            for step in range(steps + 1):
                if step in sample_at:
                    text = self._sample()
                    with self._lock:
                        self._state["samples"].append({"step": step, "text": text})
                if step % every == 0 or step == steps:
                    point = {"step": step, "train": self._measure(self.train_data), "held_out": self._measure(self.held_out)}
                    with self._lock:
                        self._state["points"].append(point)
                        self._state["step"] = step
                        self._state["seconds"] = time.perf_counter() - start
                if step == steps or self._stop.is_set():
                    break
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate(step, steps)
                loss = self._loss(self.train_data)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
            status = "stopped" if self._stop.is_set() and self._state["step"] < steps else "done"
            with self._lock:
                self._state["status"] = status
                self._state["seconds"] = time.perf_counter() - start
        except Exception as exc:  # shown on the page; the thread must not die silently
            with self._lock:
                self._state["status"] = "error"
                self._state["error"] = str(exc)
