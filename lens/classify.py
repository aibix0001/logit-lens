"""Automatic, score-based head classification.

Scores are measured on synthetic prompts with real forward passes:

- repeated random tokens (Wang et al. 2022, appendices H and I; Olsson et al. 2022):
  previous-token, duplicate-token, prefix-matching and copying scores
- IOI prompts (Wang et al. 2022): name-mover scores, and S-inhibition by path
  patching into the name movers' queries (appendix B of that paper)

Classes come from thresholds on the scores (config/thresholds.toml). A head that
meets no class stays unclassified.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from lens.ioi import IOIBatch, make_batches
from lens.model import LensModel

CLASSES = ["name_mover", "negative_name_mover", "s_inhibition", "induction", "duplicate_token", "previous_token"]

SCORE_INFO = {
    "prev_token_attention": "Mean attention from a token to the token before it, on repeated random tokens.",
    "duplicate_token_attention": "Mean attention from a repeated token to its earlier copy, on repeated random tokens.",
    "prefix_matching": "Mean attention from a repeated token to the token after its earlier copy, on repeated random tokens.",
    "copying": "Mean direct logit push on the token after the earlier copy (the correct next token), on repeated random tokens.",
    "io_attention": "Mean attention from the last position to the indirect object, on IOI prompts.",
    "s_attention": "Mean attention from the last position to both subject tokens, on IOI prompts.",
    "s2_attention": "Mean attention from the last position to the second subject token, on IOI prompts.",
    "logit_diff_direct": "Mean direct push on logit(indirect object) minus logit(subject) at the last position, on IOI prompts.",
    "s_inhibition_patch": "Relative change of the logit difference when this head's output reaches the name movers' queries from prompts with unrelated names (path patching). Negative = the head helps the name movers.",
}


@dataclass(frozen=True)
class ScoreParams:
    seed: int = 0
    random_sequences: int = 16
    random_length: int = 100
    ioi_per_template: int = 8


def _layers(model: LensModel, *names: str) -> list[str]:
    return [f"blocks.{layer}.{n}" for layer in range(model.n_layers) for n in names]


@torch.no_grad()
def random_token_scores(model: LensModel, params: ScoreParams) -> dict[str, torch.Tensor]:
    """Scores on sequences of random tokens repeated twice, each (L, H)."""
    n, device = params.random_length, model.device
    gen = torch.Generator().manual_seed(params.seed)
    bos = model.bridge.tokenizer.bos_token_id
    half = torch.randint(0, bos, (params.random_sequences, n), generator=gen)  # excludes the start token
    tokens = torch.cat([torch.full((params.random_sequences, 1), bos), half, half], dim=1).to(device)

    names = _layers(model, "attn.hook_pattern", "attn.hook_z") + ["ln_final.hook_scale"]
    _, cache = model.bridge.run_with_cache(tokens, names_filter=names)

    second = torch.arange(n + 1, 2 * n + 1, device=device)  # positions of the second copy
    scale = cache["ln_final.hook_scale"][:, second]  # (B, n, 1)
    next_token = tokens[:, second - n + 1]  # token after the earlier copy = correct next token
    direction = model.unembed_centered[:, next_token].permute(1, 2, 0)  # (B, n, d_model)

    out = {k: [] for k in ("prev_token_attention", "duplicate_token_attention", "prefix_matching", "copying")}
    for layer in range(model.n_layers):
        A = cache[f"blocks.{layer}.attn.hook_pattern"]  # (B, H, T, T)
        out["prev_token_attention"].append(torch.diagonal(A, offset=-1, dim1=-2, dim2=-1).mean(dim=(0, 2)))
        out["duplicate_token_attention"].append(A[:, :, second, second - n].mean(dim=(0, 2)))
        out["prefix_matching"].append(A[:, :, second, second - n + 1].mean(dim=(0, 2)))
        z = cache[f"blocks.{layer}.attn.hook_z"][:, second]  # (B, n, H, d_head)
        result = torch.einsum("bnhd,hdm->bnhm", z, model.W_O[layer])
        result = (result - result.mean(dim=-1, keepdim=True)) / scale[:, :, None, :]
        out["copying"].append(torch.einsum("bnhm,bnm->bnh", result, direction).mean(dim=(0, 1)))
    return {k: torch.stack(v) for k, v in out.items()}


def logit_diff(logits_end: torch.Tensor, batch_io: torch.Tensor, batch_s: torch.Tensor) -> torch.Tensor:
    rows = torch.arange(logits_end.shape[0], device=logits_end.device)
    return logits_end[rows, batch_io] - logits_end[rows, batch_s]


@torch.no_grad()
def ioi_scores(model: LensModel, batches: list[IOIBatch]) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Attention and direct-effect scores at the last position of IOI prompts, each (L, H)."""
    keys = ("io_attention", "s_attention", "s2_attention", "logit_diff_direct")
    sums = {k: torch.zeros(model.n_layers, model.n_heads, device=model.device) for k in keys}
    total, ld_sum, correct = 0, 0.0, 0
    names = _layers(model, "attn.hook_pattern", "attn.hook_z") + ["ln_final.hook_scale"]
    for b in batches:
        logits, cache = model.bridge.run_with_cache(b.tokens, names_filter=names)
        n = b.tokens.shape[0]
        ld = logit_diff(logits[:, -1], b.io, b.s)
        ld_sum += float(ld.sum())
        correct += int((ld > 0).sum())
        total += n
        scale = cache["ln_final.hook_scale"][:, -1]  # (n, 1)
        direction = (model.unembed[:, b.io] - model.unembed[:, b.s]).T  # (n, d_model)
        for layer in range(model.n_layers):
            A = cache[f"blocks.{layer}.attn.hook_pattern"][:, :, -1]  # (n, H, T) from the last position
            sums["io_attention"][layer] += A[:, :, b.io_pos].sum(0)
            sums["s_attention"][layer] += (A[:, :, b.s1_pos] + A[:, :, b.s2_pos]).sum(0)
            sums["s2_attention"][layer] += A[:, :, b.s2_pos].sum(0)
            z = cache[f"blocks.{layer}.attn.hook_z"][:, -1]  # (n, H, d_head)
            result = torch.einsum("nhd,hdm->nhm", z, model.W_O[layer])
            result = (result - result.mean(dim=-1, keepdim=True)) / scale[:, None, :]
            sums["logit_diff_direct"][layer] += torch.einsum("nhm,nm->nh", result, direction).sum(0)
    stats = {"prompts": total, "mean_logit_diff": ld_sum / total, "io_over_s_rate": correct / total}
    return {k: v / total for k, v in sums.items()}, stats


@torch.no_grad()
def path_patch_to_queries(
    model: LensModel,
    batch: IOIBatch,
    sender_layer: int,
    receivers: list[tuple[int, int]],
    source_tokens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Path patching: sender head -> receivers' queries at the last position -> logits.

    For every head of `sender_layer` at once (one copy of the batch per head):

    1. Run the IOI prompts with every head frozen to its clean output, except the
       sender, whose output comes from the run on `source_tokens` (default: the
       prompts with three unrelated names). MLPs are recomputed. Record the
       receivers' query vectors at the last position.
    2. Run the IOI prompts normally, but with the receivers' queries at the last
       position replaced by the recorded ones.

    Returns the mean logit difference after step 2, one value per sender head, (H,).
    """
    H, n = model.n_heads, batch.tokens.shape[0]
    z_names = _layers(model, "attn.hook_z")
    _, clean = model.bridge.run_with_cache(batch.tokens, names_filter=z_names)
    source = batch.tokens_abc if source_tokens is None else source_tokens
    _, other = model.bridge.run_with_cache(source, names_filter=[f"blocks.{sender_layer}.attn.hook_z"])

    tokens = batch.tokens.repeat(H, 1)  # copy k of the batch patches sender head k
    frozen = {name: clean[name].repeat(H, 1, 1, 1) for name in z_names}
    sender_name = f"blocks.{sender_layer}.attn.hook_z"
    for k in range(H):
        frozen[sender_name][k * n : (k + 1) * n, :, k] = other[sender_name][:, :, k]

    receiver_layers = sorted({layer for layer, _ in receivers})
    recorded: dict[int, torch.Tensor] = {}

    # Hook functions are built per layer: inside a hook, `hook.name` is the
    # library's canonical name, not the alias the hook was registered under.
    def freeze(name: str):
        return lambda z, hook: frozen[name]

    def record(layer: int):
        def fn(q, hook):
            recorded[layer] = q[:, -1].clone()  # (H*n, heads, d_head)

        return fn

    model.bridge.run_with_hooks(
        tokens,
        fwd_hooks=[(name, freeze(name)) for name in z_names]
        + [(f"blocks.{layer}.attn.hook_q", record(layer)) for layer in receiver_layers],
    )

    def replace(layer: int):
        def fn(q, hook):
            q = q.clone()
            for r_layer, r_head in receivers:
                if r_layer == layer:
                    q[:, -1, r_head] = recorded[layer][:, r_head]
            return q

        return fn

    logits = model.bridge.run_with_hooks(
        tokens, fwd_hooks=[(f"blocks.{layer}.attn.hook_q", replace(layer)) for layer in receiver_layers]
    )
    ld = logit_diff(logits[:, -1], batch.io.repeat(H), batch.s.repeat(H))
    return ld.view(H, n).mean(dim=1)


@torch.no_grad()
def s_inhibition_scores(model: LensModel, batches: list[IOIBatch], receivers: list[tuple[int, int]]) -> torch.Tensor:
    """Relative change in logit difference per sender head, (L, H). Zero where no path exists."""
    scores = torch.zeros(model.n_layers, model.n_heads, device=model.device)
    if not receivers:
        return scores
    last_layer = max(layer for layer, _ in receivers)
    clean_sum, total = 0.0, 0
    for b in batches:
        n = b.tokens.shape[0]
        logits = model.bridge.run_with_hooks(b.tokens, fwd_hooks=[])
        clean = float(logit_diff(logits[:, -1], b.io, b.s).mean())
        clean_sum += clean * n
        total += n
        for sender_layer in range(last_layer):  # a head cannot reach a query in its own or an earlier layer
            patched = path_patch_to_queries(model, b, sender_layer, receivers)
            scores[sender_layer] += (patched - clean) * n
    return scores / clean_sum


# ---- thresholds -> classes -------------------------------------------------------------


def meets(scores: dict[str, float], rule: dict[str, float]) -> bool:
    """A rule is a set of `<score>_min` / `<score>_max` bounds; all must hold."""
    for key, bound in rule.items():
        name, kind = key.rsplit("_", 1)
        if kind == "min" and not scores[name] >= bound:
            return False
        if kind == "max" and not scores[name] <= bound:
            return False
    return True


def classify_head(scores: dict[str, float], thresholds: dict) -> str | None:
    """First class in `order` whose rule the head meets, else None (unclassified)."""
    for name in thresholds["order"]:
        if meets(scores, thresholds["classes"][name]):
            return name
    return None


def name_movers(score_table: dict[str, list[list[float]]], thresholds: dict) -> list[tuple[int, int]]:
    rule = thresholds["classes"]["name_mover"]
    io, ld = score_table["io_attention"], score_table["logit_diff_direct"]
    return [
        (layer, head)
        for layer in range(len(io))
        for head in range(len(io[layer]))
        if meets({"io_attention": io[layer][head], "logit_diff_direct": ld[layer][head]}, rule)
    ]


def compute_scores(model: LensModel, params: ScoreParams, thresholds: dict) -> dict:
    """Run all measurements. Returns a JSON-ready dict."""
    table = {k: v.tolist() for k, v in random_token_scores(model, params).items()}
    batches = make_batches(model, params.ioi_per_template, params.seed)
    ioi, stats = ioi_scores(model, batches)
    table.update({k: v.tolist() for k, v in ioi.items()})
    receivers = name_movers(table, thresholds)
    table["s_inhibition_patch"] = s_inhibition_scores(model, batches, receivers).tolist()
    return {
        "model": model.name,
        "params": asdict(params),
        "receivers": [list(r) for r in receivers],
        "ioi": stats,
        "scores": table,
    }


def load_or_compute(model: LensModel, params: ScoreParams, thresholds: dict, path: Path) -> dict:
    """Scores are cached on disk. They are recomputed when the model, the parameters or
    the set of name movers (which the patching experiment depends on) changed."""
    if path.exists():
        data = json.loads(path.read_text())
        if (
            data.get("model") == model.name
            and data.get("params") == asdict(params)
            and data.get("receivers") == [list(r) for r in name_movers(data["scores"], thresholds)]
            and set(data["scores"]) == set(SCORE_INFO)
        ):
            return data
    data = compute_scores(model, params, thresholds)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return data


def head_table(data: dict, thresholds: dict) -> list[list[dict]]:
    """Per head: its class (or None) and all its scores."""
    scores = data["scores"]
    n_layers, n_heads = len(scores["prefix_matching"]), len(scores["prefix_matching"][0])
    table = []
    for layer in range(n_layers):
        row = []
        for head in range(n_heads):
            s = {name: scores[name][layer][head] for name in scores}
            row.append({"class": classify_head(s, thresholds), "scores": s})
        table.append(row)
    return table
