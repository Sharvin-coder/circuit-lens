"""Activation patching (a.k.a. causal tracing / interchange interventions).

Run a clean prompt and a corrupted prompt, cache the clean activations, then
re-run the corrupted prompt while overwriting a chosen activation with its
clean value. The metric is the logit difference between the correct and the
incorrect answer token, reported as the recovered fraction

    recovery = (patched_logit_diff - corrupted_logit_diff)
               / (clean_logit_diff - corrupted_logit_diff)

so 0 means the patch did nothing and 1 means it fully restored clean behavior.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import torch
from transformer_lens.utilities import get_act_name


@dataclass
class PatchingResult:
    """Result of a patching sweep.

    Attributes:
        recovery: recovered logit-diff fraction per patch location.
            ``[n_layers, seq_len]`` for residual-stream patching,
            ``[n_layers, n_heads]`` for attention-head patching.
        clean_logit_diff: mean clean logit difference (float).
        corrupted_logit_diff: mean corrupted logit difference (float).
        kind: "resid_pre" or "attn_head_z".
    """

    recovery: torch.Tensor
    clean_logit_diff: float
    corrupted_logit_diff: float
    kind: str


def logit_diff(
    logits: torch.Tensor,
    answer_tokens: torch.Tensor,
    wrong_tokens: torch.Tensor,
) -> torch.Tensor:
    """Mean (answer - wrong) logit at the final sequence position.

    Args:
        logits: ``[batch, seq, d_vocab]``.
        answer_tokens: ``[batch]`` correct-answer token ids.
        wrong_tokens: ``[batch]`` incorrect-answer token ids.
    """
    final = logits[:, -1, :]
    idx = torch.arange(final.shape[0], device=final.device)
    return (final[idx, answer_tokens] - final[idx, wrong_tokens]).mean()


def run_with_patch(model, tokens: torch.Tensor, hook_name: str, patch_fn) -> torch.Tensor:
    """Run ``model`` on ``tokens`` with ``patch_fn`` hooked at ``hook_name``.

    ``patch_fn(activation, hook)`` should modify and return the activation.
    Returns the output logits.
    """
    return model.run_with_hooks(tokens, fwd_hooks=[(hook_name, patch_fn)])


def _check_denominator(clean_ld: float, corr_ld: float) -> None:
    if abs(clean_ld - corr_ld) < 1e-6:
        raise ValueError(
            "clean and corrupted logit diffs are (nearly) identical "
            f"({clean_ld:.6f} vs {corr_ld:.6f}); the recovery fraction is "
            "undefined. Use prompts whose behavior actually differs."
        )


def _patch_resid_pos(act, hook, clean_cache=None, pos=None):
    act[:, pos, :] = clean_cache[hook.name][:, pos, :]
    return act


def _patch_head_z(act, hook, clean_cache=None, head=None):
    # z: [batch, seq, n_heads, d_head]
    act[:, :, head, :] = clean_cache[hook.name][:, :, head, :]
    return act


@torch.no_grad()
def patch_residual_stream(
    model,
    clean_tokens: torch.Tensor,
    corrupted_tokens: torch.Tensor,
    answer_tokens: torch.Tensor,
    wrong_tokens: torch.Tensor,
) -> PatchingResult:
    """Patch the clean residual stream into the corrupted run, per (layer, position).

    For every layer L and position P, the residual stream entering block L at
    position P is replaced with its clean value, and the recovered logit-diff
    fraction is recorded.

    Args:
        clean_tokens / corrupted_tokens: ``[batch, seq]`` token ids; must have
            the same shape.
        answer_tokens / wrong_tokens: ``[batch]`` token ids defining the metric
            on the *clean* task (answer should win on clean, lose on corrupted).

    Returns:
        :class:`PatchingResult` with ``recovery`` of shape ``[n_layers, seq]``.
    """
    if clean_tokens.shape != corrupted_tokens.shape:
        raise ValueError("clean and corrupted token tensors must have the same shape")

    clean_logits, clean_cache = model.run_with_cache(clean_tokens)
    corrupted_logits = model(corrupted_tokens)

    clean_ld = logit_diff(clean_logits, answer_tokens, wrong_tokens).item()
    corr_ld = logit_diff(corrupted_logits, answer_tokens, wrong_tokens).item()
    _check_denominator(clean_ld, corr_ld)

    n_layers = model.cfg.n_layers
    seq_len = clean_tokens.shape[1]
    recovery = torch.zeros(n_layers, seq_len)

    for layer in range(n_layers):
        hook_name = get_act_name("resid_pre", layer)
        for pos in range(seq_len):
            hook = partial(_patch_resid_pos, clean_cache=clean_cache, pos=pos)
            patched_logits = run_with_patch(model, corrupted_tokens, hook_name, hook)
            patched_ld = logit_diff(patched_logits, answer_tokens, wrong_tokens).item()
            recovery[layer, pos] = (patched_ld - corr_ld) / (clean_ld - corr_ld)

    return PatchingResult(
        recovery=recovery,
        clean_logit_diff=clean_ld,
        corrupted_logit_diff=corr_ld,
        kind="resid_pre",
    )


@torch.no_grad()
def patch_attn_head_z(
    model,
    clean_tokens: torch.Tensor,
    corrupted_tokens: torch.Tensor,
    answer_tokens: torch.Tensor,
    wrong_tokens: torch.Tensor,
) -> PatchingResult:
    """Patch each attention head's output (z, all positions) clean -> corrupted.

    For every (layer, head), the head's z output (the per-head attention
    result, before the output projection W_O) is replaced at all positions
    with its clean value.

    Returns:
        :class:`PatchingResult` with ``recovery`` of shape ``[n_layers, n_heads]``.
    """
    if clean_tokens.shape != corrupted_tokens.shape:
        raise ValueError("clean and corrupted token tensors must have the same shape")

    clean_logits, clean_cache = model.run_with_cache(clean_tokens)
    corrupted_logits = model(corrupted_tokens)

    clean_ld = logit_diff(clean_logits, answer_tokens, wrong_tokens).item()
    corr_ld = logit_diff(corrupted_logits, answer_tokens, wrong_tokens).item()
    _check_denominator(clean_ld, corr_ld)

    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads
    recovery = torch.zeros(n_layers, n_heads)

    for layer in range(n_layers):
        hook_name = get_act_name("z", layer)
        for head in range(n_heads):
            hook = partial(_patch_head_z, clean_cache=clean_cache, head=head)
            patched_logits = run_with_patch(model, corrupted_tokens, hook_name, hook)
            patched_ld = logit_diff(patched_logits, answer_tokens, wrong_tokens).item()
            recovery[layer, head] = (patched_ld - corr_ld) / (clean_ld - corr_ld)

    return PatchingResult(
        recovery=recovery,
        clean_logit_diff=clean_ld,
        corrupted_logit_diff=corr_ld,
        kind="attn_head_z",
    )
