"""Correctness of the forward-pass cache and its decomposition, on the real model."""

import pytest
import torch

from lens.engine import PromptTooLong, hook_names


def test_dimensions_come_from_the_model_config(model):
    hf_cfg = model.bridge.original_model.config
    assert (model.n_layers, model.n_heads, model.d_model) == (hf_cfg.n_layer, hf_cfg.n_head, hf_cfg.n_embd)
    assert model.d_vocab == hf_cfg.vocab_size


def test_run_matches_plain_huggingface_logits(model, run):
    with torch.no_grad():
        expected = model.bridge.original_model(run.tokens[None]).logits[0]
    assert torch.allclose(run.logits, expected, atol=1e-3)


def test_attention_rows_sum_to_one(run):
    sums = run.pattern.sum(dim=-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)


def test_attention_is_causal(run):
    T = run.tokens.shape[0]
    future = torch.triu(torch.ones(T, T, dtype=torch.bool, device=run.pattern.device), diagonal=1)
    assert run.pattern[..., future].abs().max() == 0


def test_source_contributions_sum_to_head_output(model, engine, run):
    """Per-source contributions add up to the head's output, checked against the
    library's own per-head output hook."""
    model.bridge.set_use_attn_result(True)
    try:
        names = [f"blocks.{layer}.attn.hook_result" for layer in range(model.n_layers)]
        with torch.no_grad():
            _, cache = model.bridge.run_with_cache(run.tokens[None], names_filter=names)
    finally:
        model.bridge.set_use_attn_result(False)

    T = run.tokens.shape[0]
    for layer in range(model.n_layers):
        reference = cache[f"blocks.{layer}.attn.hook_result"][0]  # (T, H, d_model)
        assert torch.allclose(engine.head_outputs(run, layer), reference, atol=1e-4)
        for head in range(model.n_heads):
            for dst in (0, T // 2, T - 1):
                total = engine.source_contributions(run, layer, head, dst).sum(dim=0)
                assert torch.allclose(total, reference[dst, head], atol=1e-4)


def test_head_outputs_plus_bias_sum_to_attention_layer_output(model, engine, run):
    for layer in range(model.n_layers):
        total = engine.head_outputs(run, layer).sum(dim=1) + model.b_O[layer]
        assert torch.allclose(total, run.attn_out[layer], atol=1e-4)


def test_components_sum_to_final_residual_stream(engine, run):
    total = sum(engine.components(run).values())
    assert torch.allclose(total, run.resid_post[-1], atol=1e-2, rtol=1e-4)


def test_component_logit_effects_sum_to_final_logits(model, engine, run):
    """Final norm handled explicitly: scale frozen from the real pass, then every
    component's direct effect plus the norm-bias constant equals the logits."""
    total = engine.norm_bias_logits().expand_as(run.logits).clone()
    for vec in engine.components(run).values():
        total += model.direct_logits(vec, run.final_scale, centered=False)
    assert torch.allclose(total, run.logits, atol=2e-2, rtol=1e-4)


def test_frozen_scale_is_the_real_final_norm_scale(model, run):
    assert torch.allclose(model.decode(run.resid_post[-1]), run.logits, atol=1e-3)
    x = run.resid_post[-1]
    centered = x - x.mean(dim=-1, keepdim=True)
    scale = (centered.pow(2).mean(dim=-1, keepdim=True) + model.ln_eps).sqrt()
    assert torch.allclose(scale, run.final_scale, atol=1e-4)


def test_centered_effects_differ_from_raw_only_by_a_uniform_shift(model, engine, run):
    vec = engine.head_outputs(run, 9)[:, 9]
    raw = model.direct_logits(vec, run.final_scale, centered=False)
    centered = model.direct_logits(vec, run.final_scale, centered=True)
    shift = raw - centered
    assert torch.allclose(shift, shift[:, :1].expand_as(shift), atol=1e-3)
    assert centered.mean(dim=-1).abs().max() < 1e-3


def test_prompt_length_limit(engine):
    with pytest.raises(PromptTooLong):
        engine.run("hello " * (engine.max_tokens + 1))


def test_hook_names_exist(model, run):
    with torch.no_grad():
        _, cache = model.bridge.run_with_cache(run.tokens[None], names_filter=hook_names(model.n_layers))
    assert set(hook_names(model.n_layers)) <= set(cache.keys())


def test_attention_output_push_is_the_sum_of_its_heads(model, engine, run):
    """Decoding a whole attention layer must agree with decoding its heads one by one:
    the layer output is the sum of the head outputs plus the layer bias."""
    for layer in range(model.n_layers):
        heads = model.direct_logits(engine.head_outputs(run, layer), run.final_scale[:, None, :]).sum(1)
        bias = model.direct_logits(model.b_O[layer], run.final_scale)
        whole = model.direct_logits(run.attn_out[layer], run.final_scale)
        assert torch.allclose(heads + bias, whole, atol=1e-3), layer
