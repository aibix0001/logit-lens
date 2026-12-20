"""Lenses: decode the residual stream after a layer into a next-token distribution.

A lens is a translator plus the model's own final norm and unembedding. The
translator is the swappable part:

- logit lens: identity translator
- tuned lens: one learned affine translator per layer
"""

from __future__ import annotations

import json
from typing import Protocol

import torch
from huggingface_hub import hf_hub_download

from lens.model import LensModel

TUNED_LENS_REPO = "AlignmentResearch/tuned-lens"  # Hugging Face Space with pretrained lenses


class Translator(Protocol):
    name: str

    def __call__(self, resid: torch.Tensor, layer: int) -> torch.Tensor:
        """Map the residual stream after `layer` into the space the final norm expects."""


class IdentityTranslator:
    name = "logit"

    def __call__(self, resid: torch.Tensor, layer: int) -> torch.Tensor:
        return resid


class AffineTranslator:
    """Tuned-lens translators, in the residual form the tuned-lens library uses:
    h -> h + (A h + b).

    Translator i was trained on the i-th hidden state of the model, where hidden
    state 0 is the embedding. The residual stream after layer l is hidden state
    l + 1. The last layer has no translator: its output goes to the final norm as is.
    """

    name = "tuned"

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor):
        self.weight = weight  # (n, d_model, d_model)
        self.bias = bias  # (n, d_model)

    def __call__(self, resid: torch.Tensor, layer: int) -> torch.Tensor:
        index = layer + 1
        if index >= self.weight.shape[0]:
            return resid
        return resid + resid @ self.weight[index].T + self.bias[index]


def load_tuned_translator(model: LensModel) -> AffineTranslator:
    """Load the pretrained tuned lens for this model from the tuned-lens Space."""
    folder = f"lens/{model.name}"
    config_path = hf_hub_download(TUNED_LENS_REPO, f"{folder}/config.json", repo_type="space")
    params_path = hf_hub_download(TUNED_LENS_REPO, f"{folder}/params.pt", repo_type="space")
    with open(config_path) as fh:
        config = json.load(fh)
    if config["lens_type"] != "linear_tuned_lens" or not config["bias"]:
        raise ValueError(f"unsupported tuned lens config: {config}")
    if (config["d_model"], config["num_hidden_layers"]) != (model.d_model, model.n_layers):
        raise ValueError(f"tuned lens {config} does not fit model {model.name}")
    state = torch.load(params_path, map_location=model.device, weights_only=True)
    n = config["num_hidden_layers"]
    weight = torch.stack([state[f"{i}.weight"] for i in range(n)])
    bias = torch.stack([state[f"{i}.bias"] for i in range(n)])
    return AffineTranslator(weight, bias)


@torch.no_grad()
def lens_logits(model: LensModel, translator: Translator, resid_post: torch.Tensor) -> torch.Tensor:
    """Next-token logits at every layer and position, (L, T, vocab)."""
    return torch.stack([model.decode(translator(resid_post[layer], layer)) for layer in range(resid_post.shape[0])])


def lens_probs(model: LensModel, translator: Translator, resid_post: torch.Tensor) -> torch.Tensor:
    """Next-token probabilities at every layer and position, (L, T, vocab)."""
    return lens_logits(model, translator, resid_post).softmax(dim=-1)
