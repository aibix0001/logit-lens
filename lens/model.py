"""GPT-2 loaded through TransformerLens, with the weights the engine needs."""

from __future__ import annotations

import torch
from transformer_lens.model_bridge import TransformerBridge


class LensModel:
    """Wraps a TransformerBridge. Raw Hugging Face weights, no LayerNorm folding."""

    def __init__(self, name: str = "gpt2", device: str = "cuda"):
        self.bridge = TransformerBridge.boot_transformers(name, device=device)
        self.bridge.eval()
        cfg = self.bridge.cfg
        self.name = cfg.model_name
        self.device = device
        self.n_layers: int = cfg.n_layers
        self.n_heads: int = cfg.n_heads
        self.d_model: int = cfg.d_model
        self.d_head: int = cfg.d_head
        self.d_vocab: int = cfg.d_vocab
        self.n_ctx: int = cfg.n_ctx

        # Final norm: y = (x - mean(x)) / sqrt(var(x) + eps) * gain + bias
        ln_f = self.bridge.original_model.transformer.ln_f
        self.ln_gain: torch.Tensor = ln_f.weight.detach()
        self.ln_bias: torch.Tensor = ln_f.bias.detach()
        self.ln_eps: float = ln_f.eps

        self.W_U: torch.Tensor = self.bridge.W_U.detach()  # (d_model, d_vocab)
        self.b_U: torch.Tensor = self.bridge.b_U.detach()  # (d_vocab,)
        self.W_O: torch.Tensor = self.bridge.W_O.detach()  # (layer, head, d_head, d_model)
        self.b_O: torch.Tensor = self.bridge.b_O.detach()  # (layer, d_model)

        # Gain folded into the unembedding: maps a centred, scaled residual vector to logits.
        self.unembed: torch.Tensor = self.ln_gain[:, None] * self.W_U
        # Same, with the mean over the vocabulary removed, so a value reads as
        # "change relative to the average token" (a uniform shift changes no probability).
        self.unembed_centered: torch.Tensor = self.unembed - self.unembed.mean(dim=1, keepdim=True)

    def to_tokens(self, prompt: str) -> torch.Tensor:
        """Token ids with the start token prepended, shape (seq,)."""
        return self.bridge.to_tokens(prompt, prepend_bos=True)[0]

    def token_text(self, token_id: int) -> str:
        return self.bridge.tokenizer.decode([token_id])

    def final_norm(self, resid: torch.Tensor) -> torch.Tensor:
        """The model's real final norm, applied to a full residual-stream vector."""
        centered = resid - resid.mean(dim=-1, keepdim=True)
        scale = (centered.pow(2).mean(dim=-1, keepdim=True) + self.ln_eps).sqrt()
        return centered / scale * self.ln_gain + self.ln_bias

    def decode(self, resid: torch.Tensor) -> torch.Tensor:
        """Residual stream -> logits through the real final norm and unembedding."""
        return self.final_norm(resid) @ self.W_U + self.b_U

    def direct_logits(self, vec: torch.Tensor, scale: torch.Tensor, centered: bool = True) -> torch.Tensor:
        """Direct logit effect of one residual-stream component.

        The final norm is not linear, so its scale is frozen: `scale` is the norm's
        denominator at that position in the real forward pass. With the scale frozen,
        centring and gain are linear, and the effects of all components add up to the
        logits (plus the constant from the norm bias).
        """
        vec = vec - vec.mean(dim=-1, keepdim=True)
        return (vec / scale) @ (self.unembed_centered if centered else self.unembed)
