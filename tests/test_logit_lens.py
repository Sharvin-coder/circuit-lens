import torch

from circuit_lens import logit_lens

PROMPT = "The quick brown fox jumps over the lazy"


def test_shapes_and_layer_count(tiny_model):
    k = 4
    res = logit_lens(tiny_model, PROMPT, top_k=k)
    n_points = tiny_model.cfg.n_layers + 1
    assert len(res.layer_names) == n_points
    assert len(res.top_tokens) == n_points
    assert all(len(row) == k for row in res.top_tokens)
    assert res.top_logits.shape == (n_points, k)
    assert res.target_logit is None and res.target_rank is None


def test_topk_is_sorted_descending(tiny_model):
    res = logit_lens(tiny_model, PROMPT, top_k=5)
    diffs = res.top_logits[:, 1:] - res.top_logits[:, :-1]
    assert (diffs <= 1e-6).all()


def test_final_layer_matches_model_output(tiny_model):
    """With the final LN applied, the last decoded point must reproduce the
    model's actual output logits at the final position."""
    target = " dog"
    res = logit_lens(tiny_model, PROMPT, target=target)
    logits = tiny_model(tiny_model.to_tokens(PROMPT))
    final = logits[0, -1]
    tid = tiny_model.to_single_token(target)
    assert torch.allclose(res.target_logit[-1], final[tid], atol=1e-3)
    # rank consistency: rank 0 iff target is the argmax
    is_argmax = final.argmax().item() == tid
    assert (res.target_rank[-1].item() == 0) == is_argmax


def test_final_layer_top1_is_model_argmax(tiny_model):
    res = logit_lens(tiny_model, PROMPT, top_k=1)
    logits = tiny_model(tiny_model.to_tokens(PROMPT))
    argmax_tok = tiny_model.to_string(logits[0, -1].argmax().item())
    assert res.top_tokens[-1][0] == argmax_tok


def test_rank_definition(tiny_model):
    """Rank of the model's top predicted token at the final layer must be 0."""
    logits = tiny_model(tiny_model.to_tokens(PROMPT))
    top_tok = tiny_model.to_string(logits[0, -1].argmax().item())
    res = logit_lens(tiny_model, PROMPT, target=top_tok)
    assert res.target_rank[-1].item() == 0
