"""Turn one cached run into the JSON the front end reads. No forward pass happens here."""

from __future__ import annotations

import torch

from lens.engine import Engine, Run
from lens.lenses import Translator, lens_probs

HEAD_FIRST = (1, 0, 2)  # (position, head, k) -> (head, position, k)


def _round(t: torch.Tensor, digits: int) -> list:
    """Round in float64 so the JSON stays short (0.1234, not 0.12340000271797)."""
    scale = 10**digits
    return (t.double() * scale).round().div(scale).tolist()


def _top(logits: torch.Tensor, k: int, order: tuple[int, ...] | None = None) -> dict:
    """Most pushed-up and most pushed-down tokens along the last axis. `order` permutes the result's axes."""
    up = logits.topk(k, dim=-1)
    down = (-logits).topk(k, dim=-1)

    def arrange(t: torch.Tensor) -> torch.Tensor:
        return t if order is None else t.permute(order)

    return {
        "up_ids": arrange(up.indices).tolist(),
        "up": _round(arrange(up.values), 3),
        "down_ids": arrange(down.indices).tolist(),
        "down": _round(-arrange(down.values), 3),
    }


def _collect_ids(obj, found: set[int]) -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key.endswith("ids"):
                found.update(torch.tensor(value).flatten().tolist())
            else:
                _collect_ids(value, found)
    elif isinstance(obj, list):
        for value in obj:
            _collect_ids(value, found)


@torch.no_grad()
def build_payload(engine: Engine, run: Run, translators: list[Translator], push_top_k: int, lens_top_k: int) -> dict:
    m = engine.model
    one = torch.ones(1, device=run.final_scale.device)

    head_push, source_push = [], []
    for layer in range(m.n_layers):
        # Total push of each head at each position: the head's output through the
        # final norm (scale frozen at that position) and the unembedding.
        total = m.direct_logits(engine.head_outputs(run, layer), run.final_scale[:, None, :])
        head_push.append(_top(total, push_top_k, HEAD_FIRST))
        # Push of each source at full attention and unit scale. The push of source j
        # at position i is this times attention[i][j] / final_scale[i].
        source = m.direct_logits(engine.source_outputs(run, layer), one)
        source_push.append(_top(source, push_top_k, HEAD_FIRST))

    answer = run.logits.argmax(dim=-1)  # the model's final prediction at each position
    lenses = {}
    for translator in translators:
        probs = lens_probs(m, translator, run.resid_post)  # (L, T, vocab)
        top = probs.topk(lens_top_k, dim=-1)
        answer_prob = probs.gather(-1, answer[None, :, None].expand(probs.shape[0], -1, 1))[..., 0]
        lenses[translator.name] = {
            "top_ids": top.indices.tolist(),
            "top_probs": _round(top.values, 4),
            "answer_prob": _round(answer_prob, 4),
        }

    # Layer outputs decoded on their own. They are single components of the residual
    # stream, so they get the same map as the heads: the direct logit effect with the
    # final norm's scale frozen at each position.
    components = {}
    for name, vec in (("attn", run.attn_out), ("mlp", run.mlp_out)):
        push = m.direct_logits(vec, run.final_scale)  # (L, T, vocab)
        block = _top(push, lens_top_k)
        block["answer"] = _round(push.gather(-1, answer[None, :, None].expand(push.shape[0], -1, 1))[..., 0], 3)
        components[name] = block

    payload = {
        "prompt": run.prompt,
        "token_ids": run.tokens.tolist(),
        "attention": _round(run.pattern, 4),  # [layer][head][looking token][token looked at]
        "final_scale": _round(run.final_scale[:, 0], 4),
        "head_push": head_push,  # [layer]{...}[head][position][k]
        "source_push": source_push,  # [layer]{...}[head][source][k]
        "answer_ids": answer.tolist(),
        "lenses": lenses,  # {name}{...}[layer][position][k]
        "components": components,  # {attn, mlp}{...}[layer][position]([k])
    }
    ids: set[int] = set(payload["token_ids"])
    _collect_ids(payload, ids)
    payload["vocab"] = {str(i): m.token_text(i) for i in sorted(ids)}
    return payload
