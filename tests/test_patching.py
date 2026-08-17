import pytest
import torch
from transformer_lens.utilities import get_act_name

from circuit_lens import (
    logit_diff,
    patch_attn_head_z,
    patch_residual_stream,
    run_with_patch,
)

CLEAN = "The cat sat on the mat"
CORRUPTED = "The dog sat on the mat"  # differs at exactly one token


def _setup(model):
    clean_tokens = model.to_tokens(CLEAN)
    corrupted_tokens = model.to_tokens(CORRUPTED)
    assert clean_tokens.shape == corrupted_tokens.shape
    answer = torch.tensor([model.to_single_token(" cat")])
    wrong = torch.tensor([model.to_single_token(" dog")])
    return clean_tokens, corrupted_tokens, answer, wrong


def test_logit_diff_basic():
    logits = torch.zeros(2, 3, 10)
    logits[0, -1, 4] = 2.0
    logits[0, -1, 7] = 0.5
    logits[1, -1, 4] = 1.0
    logits[1, -1, 7] = 3.0
    answer = torch.tensor([4, 4])
    wrong = torch.tensor([7, 7])
    # mean of (2.0-0.5) and (1.0-3.0) = (1.5 - 2.0)/2 = -0.25
    assert torch.isclose(logit_diff(logits, answer, wrong), torch.tensor(-0.25))


def test_full_layer0_patch_restores_clean_logits(tiny_model):
    """Bookkeeping check: patching the clean resid_pre at layer 0 at ALL
    positions into the corrupted run must reproduce the clean run exactly
    (recovery of 100% of the clean logits)."""
    clean_tokens, corrupted_tokens, _, _ = _setup(tiny_model)
    clean_logits, clean_cache = tiny_model.run_with_cache(clean_tokens)

    hook_name = get_act_name("resid_pre", 0)

    def patch_all(act, hook):
        return clean_cache[hook.name]

    patched_logits = run_with_patch(tiny_model, corrupted_tokens, hook_name, patch_all)
    assert torch.allclose(patched_logits, clean_logits, atol=1e-4)


def test_resid_patch_at_differing_position_recovers_one(tiny_model):
    """The prompts differ at exactly one token. Patching layer-0 resid_pre at
    that position makes the whole forward pass identical to the clean run, so
    the recovered fraction there must be 1.0; patching layer 0 at unchanged
    positions must recover ~0."""
    clean_tokens, corrupted_tokens, answer, wrong = _setup(tiny_model)
    diff_pos = (clean_tokens[0] != corrupted_tokens[0]).nonzero().item()

    res = patch_residual_stream(
        tiny_model, clean_tokens, corrupted_tokens, answer, wrong
    )
    n_layers, seq_len = tiny_model.cfg.n_layers, clean_tokens.shape[1]
    assert res.recovery.shape == (n_layers, seq_len)
    assert torch.isfinite(res.recovery).all()
    assert res.recovery[0, diff_pos].item() == pytest.approx(1.0, abs=1e-3)
    for pos in range(seq_len):
        if pos != diff_pos:
            assert res.recovery[0, pos].item() == pytest.approx(0.0, abs=1e-3)


def test_head_patch_shapes_and_full_union_bound(tiny_model):
    clean_tokens, corrupted_tokens, answer, wrong = _setup(tiny_model)
    res = patch_attn_head_z(tiny_model, clean_tokens, corrupted_tokens, answer, wrong)
    assert res.recovery.shape == (tiny_model.cfg.n_layers, tiny_model.cfg.n_heads)
    assert torch.isfinite(res.recovery).all()
    assert res.clean_logit_diff > res.corrupted_logit_diff


def test_identical_prompts_raise(tiny_model):
    clean_tokens, _, answer, wrong = _setup(tiny_model)
    with pytest.raises(ValueError, match="identical"):
        patch_residual_stream(tiny_model, clean_tokens, clean_tokens, answer, wrong)


def test_shape_mismatch_raises(tiny_model):
    clean_tokens, _, answer, wrong = _setup(tiny_model)
    short = clean_tokens[:, :-1]
    with pytest.raises(ValueError, match="same shape"):
        patch_residual_stream(tiny_model, clean_tokens, short, answer, wrong)
