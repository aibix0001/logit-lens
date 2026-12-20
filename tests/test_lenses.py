import pytest
import torch

from lens.lenses import AffineTranslator, IdentityTranslator, lens_probs, load_tuned_translator


@pytest.fixture(scope="module")
def tuned(model):
    return load_tuned_translator(model)


def kl_to_final(probs: torch.Tensor) -> torch.Tensor:
    """KL(final || layer) averaged over positions, one value per layer."""
    final = probs[-1]
    return (final * (final.clamp_min(1e-12).log() - probs.clamp_min(1e-12).log())).sum(-1).mean(-1)


def test_logit_lens_last_layer_is_the_model_output(model, run):
    probs = lens_probs(model, IdentityTranslator(), run.resid_post)
    assert torch.allclose(probs[-1], run.logits.softmax(-1), atol=1e-5)


def test_tuned_lens_last_layer_is_the_model_output(model, run, tuned):
    probs = lens_probs(model, tuned, run.resid_post)
    assert torch.allclose(probs[-1], run.logits.softmax(-1), atol=1e-5)


def test_lens_rows_are_distributions(model, run, tuned):
    for translator in (IdentityTranslator(), tuned):
        sums = lens_probs(model, translator, run.resid_post).sum(-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-4)


def test_tuned_lens_has_one_translator_per_layer(model, tuned):
    assert tuned.weight.shape == (model.n_layers, model.d_model, model.d_model)
    assert tuned.bias.shape == (model.n_layers, model.d_model)


def test_tuned_lens_is_closer_to_the_final_output_than_logit_lens(model, engine, tuned):
    """The translators were trained to minimise KL to the final output. If the
    layer indexing were off, this would fail."""
    prompts = [
        "When Mary and John went to the store, John gave a drink to",
        "The Eiffel Tower is located in the city of",
        "In 1969, Neil Armstrong became the first person to walk on the",
    ]
    for prompt in prompts:
        resid = engine.run(prompt).resid_post
        kl_logit = kl_to_final(lens_probs(model, IdentityTranslator(), resid))
        kl_tuned = kl_to_final(lens_probs(model, tuned, resid))
        assert (kl_tuned[:-1] < kl_logit[:-1]).all(), (kl_logit, kl_tuned)


def test_wrong_layer_index_is_worse(model, engine, tuned):
    """Shifting the translators by one layer must hurt: guards the index mapping."""
    resid = engine.run("The Eiffel Tower is located in the city of").resid_post
    shifted = AffineTranslator(tuned.weight[1:], tuned.bias[1:])  # translator l+2 at layer l
    assert kl_to_final(lens_probs(model, tuned, resid))[:-2].mean() < kl_to_final(lens_probs(model, shifted, resid))[:-2].mean()
