import pytest
import torch

from circuit_lens import induction_scores, score_induction_from_pattern


def _stripe_pattern(seq_len, n_heads, perfect_head, prepend_bos=False):
    """Hand-built attention pattern: `perfect_head` puts weight 1.0 on the
    induction stripe; all other heads attend uniformly (causal)."""
    offset = 1 if prepend_bos else 0
    total = 2 * seq_len + offset
    pattern = torch.zeros(1, n_heads, total, total)
    for h in range(n_heads):
        for q in range(total):
            pattern[0, h, q, : q + 1] = 1.0 / (q + 1)  # uniform causal
    for q in range(seq_len + offset, total):
        pattern[0, perfect_head, q, :] = 0.0
        pattern[0, perfect_head, q, q - seq_len + 1] = 1.0
    return pattern


def test_perfect_stripe_scores_one():
    seq_len, n_heads = 4, 3
    pattern = _stripe_pattern(seq_len, n_heads, perfect_head=1)
    scores = score_induction_from_pattern(pattern, seq_len, prepend_bos=False)
    assert scores.shape == (n_heads,)
    assert scores[1].item() == pytest.approx(1.0)
    assert scores[0].item() < 0.3 and scores[2].item() < 0.3


def test_stripe_with_bos_offset():
    seq_len, n_heads = 5, 2
    pattern = _stripe_pattern(seq_len, n_heads, perfect_head=0, prepend_bos=True)
    scores = score_induction_from_pattern(pattern, seq_len, prepend_bos=True)
    assert scores[0].item() == pytest.approx(1.0)


def test_wrong_length_raises():
    pattern = torch.zeros(1, 2, 9, 9)
    with pytest.raises(ValueError, match="expected"):
        score_induction_from_pattern(pattern, seq_len=5, prepend_bos=False)


def test_scores_bounded_and_ranked(tiny_model):
    res = induction_scores(tiny_model, seq_len=16, n_seqs=4, seed=0)
    assert res.scores.shape == (tiny_model.cfg.n_layers, tiny_model.cfg.n_heads)
    assert (res.scores >= 0).all() and (res.scores <= 1).all()
    ranked_scores = [s for _, _, s in res.ranked]
    assert ranked_scores == sorted(ranked_scores, reverse=True)
    assert len(res.ranked) == tiny_model.cfg.n_layers * tiny_model.cfg.n_heads


def test_attn_only_2l_top_induction_head_in_layer_1(tiny_model):
    """attn-only-2l is the classic 2-layer model with strong induction heads;
    they can only live in layer 1 (layer 0 has no earlier head to compose with)."""
    res = induction_scores(tiny_model, seq_len=16, n_seqs=8, seed=0)
    top_layer, _, top_score = res.ranked[0]
    assert top_layer == 1
    assert top_score > 0.3


def test_seed_reproducibility(tiny_model):
    a = induction_scores(tiny_model, seq_len=8, n_seqs=2, seed=0)
    b = induction_scores(tiny_model, seq_len=8, n_seqs=2, seed=0)
    assert torch.allclose(a.scores, b.scores)
