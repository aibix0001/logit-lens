"""KV-cache exhibit: the same greedy generation with and without the cache, timed."""

from __future__ import annotations

import statistics
import time

import torch

from lens.model import LensModel

REPEATS = 3
MAX_NEW_TOKENS = 128


def _now(device: str) -> float:
    if device.startswith("cuda"):
        torch.cuda.synchronize()  # wait for the GPU, otherwise the clock stops too early
    return time.perf_counter()


@torch.no_grad()
def measure(model: LensModel, tokens: torch.Tensor, new_tokens: int) -> dict:
    """Generate `new_tokens` tokens greedily, once with the key-value cache and once without.

    With the cache, the prompt is processed once (prefill) and every later step feeds
    one token; the keys and values of all earlier tokens are reused. Without it, every
    step runs the whole sequence again. Both runs see the same tokens, so their logits
    can be compared. Each timing is the median of `REPEATS` runs.
    """
    hf = model.bridge.original_model
    device = model.device
    ids = tokens[None]
    hf(ids)  # warm-up: the first call after a pause is slower and would distort step 1

    def cached_run() -> tuple[float, list[float], list[torch.Tensor], list[int]]:
        start = _now(device)
        out = hf(ids, use_cache=True)
        prefill = _now(device) - start
        times, logits, chosen = [], [out.logits[0, -1]], []
        for _ in range(new_tokens):
            nxt = logits[-1].argmax().view(1, 1)
            chosen.append(int(nxt))
            start = _now(device)
            out = hf(nxt, past_key_values=out.past_key_values, use_cache=True)
            times.append(_now(device) - start)
            logits.append(out.logits[0, -1])
        return prefill, times, logits, chosen

    def plain_run(chosen: list[int]) -> tuple[float, list[float], list[torch.Tensor]]:
        seq = ids
        start = _now(device)
        out = hf(seq, use_cache=False)
        first = _now(device) - start
        times, logits = [], [out.logits[0, -1]]
        for token in chosen:
            seq = torch.cat([seq, torch.tensor([[token]], device=seq.device)], dim=1)
            start = _now(device)
            out = hf(seq, use_cache=False)
            times.append(_now(device) - start)
            logits.append(out.logits[0, -1])
        return first, times, logits

    cached = [cached_run() for _ in range(REPEATS)]
    chosen = cached[0][3]
    plain = [plain_run(chosen) for _ in range(REPEATS)]

    def median(values) -> float:
        return statistics.median(values) * 1000  # milliseconds

    n_prompt = len(tokens)
    steps = []
    for i, token in enumerate(chosen):
        with_cache = cached[0][2][i + 1]
        without = plain[0][2][i + 1]
        steps.append(
            {
                "token_id": token,
                "text": model.token_text(token),
                "length": n_prompt + i + 1,  # tokens in the sequence when this step ran
                "ms_cached": median(run[1][i] for run in cached),
                "ms_plain": median(run[1][i] for run in plain),
                "max_logit_diff": float((with_cache - without).abs().max()),
                "same_choice": int(with_cache.argmax()) == int(without.argmax()),
            }
        )
    total = n_prompt + new_tokens
    return {
        "n_prompt": n_prompt,
        "repeats": REPEATS,
        "device": device,
        "prefill_ms": median(run[0] for run in cached),
        "first_plain_ms": median(run[0] for run in plain),
        "steps": steps,
        "total_cached_ms": sum(s["ms_cached"] for s in steps),
        "total_plain_ms": sum(s["ms_plain"] for s in steps),
        # keys and values: one vector of d_model numbers each, per layer and per token, 4 bytes a number
        "cache_bytes": 2 * model.n_layers * total * model.d_model * 4,
        "cache_bytes_per_token": 2 * model.n_layers * model.d_model * 4,
    }
