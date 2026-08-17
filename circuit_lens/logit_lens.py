"""Logit lens: decode the residual stream at every layer through the unembedding.

The residual stream after each block is projected through the model's final
LayerNorm and unembedding matrix, giving a per-layer "guess" at the next token.
See nostalgebraist (2020), "interpreting GPT: the logit lens".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class LogitLensResult:
    """Per-layer decoding of the residual stream at one sequence position.

    Attributes:
        layer_names: labels for each decoded point (embeddings, then each block's
            output), length ``n_points = n_layers + 1``.
        top_tokens: ``n_points`` lists of the top-k token strings at each layer.
        top_logits: ``[n_points, k]`` tensor of the corresponding logits,
            sorted descending along the last dimension.
        target_token: the token string whose trajectory was tracked (or None).
        target_logit: ``[n_points]`` logit of the target token per layer
            (None if no target given).
        target_rank: ``[n_points]`` integer rank of the target token per layer,
            0 = the model's top prediction (None if no target given).
    """

    layer_names: list[str]
    top_tokens: list[list[str]]
    top_logits: torch.Tensor
    target_token: Optional[str] = None
    target_logit: Optional[torch.Tensor] = None
    target_rank: Optional[torch.Tensor] = None


@torch.no_grad()
def logit_lens(
    model,
    prompt: str,
    target: Optional[str] = None,
    top_k: int = 5,
    pos: int = -1,
) -> LogitLensResult:
    """Decode the residual stream at every layer through the unembedding.

    Args:
        model: a ``transformer_lens.HookedTransformer``.
        prompt: the input prompt (BOS is prepended by the model's tokenizer
            settings).
        target: optional single-token string (e.g. ``" Paris"``) whose logit
            and rank are tracked across layers.
        top_k: number of top tokens to record per layer.
        pos: sequence position to decode (default: final position).

    Returns:
        A :class:`LogitLensResult`. The decoded points are the residual stream
        *before* block 0 (the embeddings) and after each of the ``n_layers``
        blocks; the final LayerNorm is applied to every point before
        unembedding, so the last point reproduces the model's actual output
        logits at ``pos``.
    """
    tokens = model.to_tokens(prompt)
    _, cache = model.run_with_cache(tokens)

    # [n_points, batch, d_model]; apply_ln folds in the final LayerNorm scale.
    resid, labels = cache.accumulated_resid(
        layer=None, apply_ln=True, pos_slice=pos, return_labels=True
    )
    logits = resid[:, 0, :] @ model.W_U + model.b_U  # [n_points, d_vocab]

    top = logits.topk(top_k, dim=-1)
    top_tokens = [
        [model.to_string(tok.item()) for tok in row] for row in top.indices
    ]

    target_logit = None
    target_rank = None
    if target is not None:
        tid = model.to_single_token(target)
        target_logit = logits[:, tid].clone()
        # rank 0 == argmax; count strictly larger logits.
        target_rank = (logits > logits[:, tid].unsqueeze(-1)).sum(dim=-1)

    return LogitLensResult(
        layer_names=list(labels),
        top_tokens=top_tokens,
        top_logits=top.values,
        target_token=target,
        target_logit=target_logit,
        target_rank=target_rank,
    )
