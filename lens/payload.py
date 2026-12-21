"""Turn one cached run into the JSON the front end reads. No forward pass happens here."""

from __future__ import annotations

import torch

from lens.engine import Engine, Run
from lens.lenses import Translator, lens_logits

HEAD_FIRST = (1, 0, 2)  # (position, head, k) -> (head, position, k)


def _round(t: torch.Tensor, digits: int) -> list:
    """Round in float64 so the JSON stays short (0.1234, not 0.12340000271797)."""
    scale = 10**digits
    return (t.double() * scale).round().div(scale).tolist()


def _top(
    logits: torch.Tensor, k: int, order: tuple[int, ...] | None = None, down: bool = True, digits: int = 3
) -> dict:
    """Largest and, with `down`, smallest values along the last axis. `order` permutes the result's axes."""

    def arrange(t: torch.Tensor) -> torch.Tensor:
        return t if order is None else t.permute(order)

    up = logits.topk(k, dim=-1)
    block = {"up_ids": arrange(up.indices).tolist(), "up": _round(arrange(up.values), digits)}
    if down:
        low = (-logits).topk(k, dim=-1)
        block |= {"down_ids": arrange(low.indices).tolist(), "down": _round(-arrange(low.values), digits)}
    return block


def _decoded(
    logits: torch.Tensor,
    answer: torch.Tensor,
    k: int,
    temperatures: list[float] | None,
    down: bool,
    following: torch.Tensor | None = None,
) -> dict:
    """Logits (L, T, vocab) -> what the front end needs to show them under any function.

    The listed values are centred logits, x = logit - mean over the vocabulary. With
    `mean` and `log_z` the front end gets the rest without the full vocabulary:

        logit                        = x + mean
        log-softmax at temperature t = x / t - log_z[t]     (softmax = exp of it)

    where log_z[t] is the log of the sum of exp(x / t) over the vocabulary. All of
    these keep the order of the tokens, so one list of ids serves every function.
    Without `temperatures` the block has no `log_z`: one part of the residual stream
    has no probabilities, so the front end never applies softmax to it.

    `following` holds the token that follows each position in the sequence, (T - 1,).
    With it the block also carries `next`: that token's centred logit, (L, T - 1).
    """
    mean = logits.mean(dim=-1, keepdim=True)
    x = logits - mean
    # 4 digits: a low temperature multiplies the rounding error of x
    block = _top(x, k, down=down, digits=4)
    block["answer"] = _round(x.gather(-1, answer[None, :, None].expand(x.shape[0], -1, 1))[..., 0], 4)
    block["mean"] = _round(mean[..., 0], 3)
    if temperatures is not None:
        block["log_z"] = _round(torch.stack([(x / t).logsumexp(dim=-1) for t in temperatures], dim=-1), 4)
    if following is not None:
        index = following[None, :, None].expand(x.shape[0], -1, 1)
        block["next"] = _round(x[:, :-1].gather(-1, index)[..., 0], 4)
    return block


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
def build_payload(
    engine: Engine,
    run: Run,
    translators: list[Translator],
    push_top_k: int,
    lens_top_k: int,
    temperatures: list[float],
) -> dict:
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
        logits = lens_logits(m, translator, run.resid_post)  # (L, T, vocab)
        lenses[translator.name] = _decoded(
            logits, answer, lens_top_k, temperatures, down=False, following=run.tokens[1:]
        )

    # Layer outputs decoded on their own. They are single components of the residual
    # stream, so they get the same map as the heads: the direct logit effect with the
    # final norm's scale frozen at each position.
    components = {}
    for name, vec in (("attn", run.attn_out), ("mlp", run.mlp_out)):
        push = m.direct_logits(vec, run.final_scale, centered=False)  # (L, T, vocab)
        components[name] = _decoded(push, answer, lens_top_k, None, down=True)

    payload = {
        "prompt": run.prompt,
        "n_prompt": run.n_prompt,  # token_ids from here on were generated
        "token_ids": run.tokens.tolist(),
        "attention": _round(run.pattern, 4),  # [layer][head][looking token][token looked at]
        "final_scale": _round(run.final_scale[:, 0], 4),
        "head_push": head_push,  # [layer]{...}[head][position][k]
        "source_push": source_push,  # [layer]{...}[head][source][k]
        "answer_ids": answer.tolist(),
        "temperatures": temperatures,  # the last axis of every log_z; lenses only
        "lenses": lenses,  # {name}{...}[layer][position]([k]); `next` has no last position
        "components": components,  # {attn, mlp}{...}[layer][position]([k])
    }
    ids: set[int] = set(payload["token_ids"])
    _collect_ids(payload, ids)
    payload["vocab"] = {str(i): m.token_text(i) for i in sorted(ids)}
    # The model's output at the last position for the whole vocabulary: centred logits,
    # largest first, without ids. With it the browser shows what top-k, top-p and min-p
    # would cut at any temperature, before a token is generated.
    last = run.logits[-1].double()
    payload["last_sorted"] = _round((last - last.mean()).sort(descending=True).values, 4)
    return payload
