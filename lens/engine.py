"""One forward pass per prompt, cached, and the decomposition read from that cache."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from lens.model import LensModel


class PromptTooLong(ValueError):
    pass


@dataclass
class Run:
    """Everything cached from one forward pass. Shapes use L layers, H heads, T tokens."""

    prompt: str
    tokens: torch.Tensor  # (T,)
    logits: torch.Tensor  # (T, vocab)
    pattern: torch.Tensor  # (L, H, T, T)  attention, row = looking token, column = token looked at
    v: torch.Tensor  # (L, T, H, d_head)  value vector of each source token
    z: torch.Tensor  # (L, T, H, d_head)  values mixed by the attention pattern
    embed: torch.Tensor  # (T, d_model)  token + position embedding
    attn_out: torch.Tensor  # (L, T, d_model)  attention layer output, all heads + bias
    mlp_out: torch.Tensor  # (L, T, d_model)
    resid_post: torch.Tensor  # (L, T, d_model)  residual stream after each layer
    final_scale: torch.Tensor  # (T, 1)  denominator of the final norm


def hook_names(n_layers: int) -> list[str]:
    names = ["hook_embed", "hook_pos_embed", "ln_final.hook_scale"]
    for layer in range(n_layers):
        names += [
            f"blocks.{layer}.attn.hook_pattern",
            f"blocks.{layer}.attn.hook_v",
            f"blocks.{layer}.attn.hook_z",
            f"blocks.{layer}.hook_attn_out",
            f"blocks.{layer}.hook_mlp_out",
            f"blocks.{layer}.hook_resid_post",
        ]
    return names


class Engine:
    def __init__(self, model: LensModel, max_tokens: int = 64):
        self.model = model
        self.max_tokens = max_tokens
        self._names = hook_names(model.n_layers)

    @torch.no_grad()
    def run(self, prompt: str) -> Run:
        """The one real forward pass for a prompt."""
        m = self.model
        tokens = m.to_tokens(prompt)
        if tokens.shape[0] > self.max_tokens:
            raise PromptTooLong(
                f"prompt has {tokens.shape[0]} tokens including the start token; the limit is {self.max_tokens}"
            )
        logits, cache = m.bridge.run_with_cache(tokens[None], names_filter=self._names)

        def stack(name: str) -> torch.Tensor:
            return torch.stack([cache[f"blocks.{layer}.{name}"][0] for layer in range(m.n_layers)])

        return Run(
            prompt=prompt,
            tokens=tokens,
            logits=logits[0],
            pattern=stack("attn.hook_pattern"),
            v=stack("attn.hook_v"),
            z=stack("attn.hook_z"),
            embed=cache["hook_embed"][0] + cache["hook_pos_embed"][0],
            attn_out=stack("hook_attn_out"),
            mlp_out=stack("hook_mlp_out"),
            resid_post=stack("hook_resid_post"),
            final_scale=cache["ln_final.hook_scale"][0],
        )

    # ---- per-head quantities, all derived from the cache -------------------------------

    def head_outputs(self, run: Run, layer: int) -> torch.Tensor:
        """Output of every head of a layer at every position, (T, H, d_model). No layer bias."""
        return torch.einsum("thd,hdm->thm", run.z[layer], self.model.W_O[layer])

    def source_outputs(self, run: Run, layer: int) -> torch.Tensor:
        """What each source token would write through each head at full attention, (T, H, d_model).

        This is the head's OV map applied to the residual stream at the source.
        """
        return torch.einsum("jhd,hdm->jhm", run.v[layer], self.model.W_O[layer])

    def source_contributions(self, run: Run, layer: int, head: int, dst: int) -> torch.Tensor:
        """Contribution of every source token to one head's output at `dst`, (T, d_model).

        Row j is attention(dst -> j) times the head's OV output for source j.
        The rows add up to the head's output at `dst`.
        """
        weights = run.pattern[layer, head, dst]  # (T,)
        return weights[:, None] * self.source_outputs(run, layer)[:, head]

    def components(self, run: Run) -> dict[str, torch.Tensor]:
        """Every additive piece of the final residual stream, each (T, d_model)."""
        m = self.model
        parts = {"embed": run.embed}
        for layer in range(m.n_layers):
            heads = self.head_outputs(run, layer)
            for head in range(m.n_heads):
                parts[f"head.{layer}.{head}"] = heads[:, head]
            parts[f"attn_bias.{layer}"] = m.b_O[layer].expand_as(run.embed)
            parts[f"mlp.{layer}"] = run.mlp_out[layer]
        return parts

    def norm_bias_logits(self) -> torch.Tensor:
        """Constant logit term from the final norm's bias (and the unembedding bias), (vocab,)."""
        return self.model.ln_bias @ self.model.W_U + self.model.b_U
