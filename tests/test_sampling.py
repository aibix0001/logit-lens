"""The sampling filters against the Hugging Face warpers they follow."""

import pytest
import torch
from transformers.generation.logits_process import MinPLogitsWarper, TopKLogitsWarper, TopPLogitsWarper

from lens.engine import keep_mask

CASES = [
    (0, 1.0, 0.0),
    (5, 1.0, 0.0),
    (0, 0.9, 0.0),
    (0, 1.0, 0.1),
    (40, 0.95, 0.0),
    (40, 0.5, 0.05),
    (1, 0.9, 0.5),
    (0, 0.01, 0.0),
    (0, 1.0, 1.0),
    (3, 0.999, 0.3),
]


def reference(scores: torch.Tensor, top_k: int, top_p: float, min_p: float) -> torch.Tensor:
    """Tokens the transformers warpers leave, applied in the order `generate` uses."""
    scores = scores[None]
    if top_k > 0:
        scores = TopKLogitsWarper(top_k=top_k)(None, scores)
    if top_p < 1:
        scores = TopPLogitsWarper(top_p=top_p)(None, scores)
    if min_p > 0:
        scores = MinPLogitsWarper(min_p=min_p)(None, scores)
    return scores[0].isfinite()


@pytest.mark.parametrize("top_k,top_p,min_p", CASES)
def test_keep_mask_matches_the_transformers_warpers(top_k, top_p, min_p):
    generator = torch.Generator().manual_seed(top_k * 1000 + int(top_p * 100) + int(min_p * 100))
    for temperature in (0.5, 1.0, 2.0):
        scores = torch.randn(500, generator=generator, dtype=torch.float64) * 3 / temperature
        mask = keep_mask(scores.softmax(-1), top_k, top_p, min_p)
        assert mask.equal(reference(scores, top_k, top_p, min_p))
        assert mask[scores.argmax()]  # the most probable token always stays


def test_filters_keep_the_most_probable_tokens():
    probs = torch.tensor([0.5, 0.2, 0.15, 0.1, 0.05], dtype=torch.float64)
    assert keep_mask(probs).all()
    assert keep_mask(probs, top_k=2).tolist() == [True, True, False, False, False]
    # 0.5 + 0.2 is below 0.8, so the token that crosses the mark stays as well
    assert keep_mask(probs, top_p=0.8).tolist() == [True, True, True, False, False]
    # the mark is 0.3 times 0.5 = 0.15
    assert keep_mask(probs, min_p=0.3).tolist() == [True, True, True, False, False]
    # top-p sees what top-k left, rescaled: 0.5 / 0.7 is above 0.6 already
    assert keep_mask(probs, top_k=2, top_p=0.6).tolist() == [True, False, False, False, False]
