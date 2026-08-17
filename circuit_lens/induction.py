"""Induction-head scoring.

Feed the model sequences of random tokens repeated twice. An induction head,
reading a token at position ``t`` in the second half, attends back to the
token *after* the previous occurrence of the same token, i.e. to position
``t - seq_len + 1``, and predicts that token. Every head is scored by its
average attention weight on that diagonal "induction stripe".
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class InductionResult:
    """Induction scores for every head.

    Attributes:
        scores: ``[n_layers, n_heads]`` mean induction-stripe attention.
        ranked: list of ``(layer, head, score)`` sorted descending by score.
        seq_len: length of the (un-repeated) random block.
        n_seqs: number of random sequences averaged over.
    """

    scores: torch.Tensor
    ranked: list[tuple[int, int, float]]
    seq_len: int
    n_seqs: int


def score_induction_from_pattern(
    pattern: torch.Tensor, seq_len: int, prepend_bos: bool = True
) -> torch.Tensor:
    """Score heads from an attention pattern on a twice-repeated sequence.

    Args:
        pattern: ``[batch, n_heads, q_len, k_len]`` attention pattern for
            tokens laid out as ``([BOS] +) rand + rand`` where ``rand`` has
            length ``seq_len``.
        seq_len: length of the random block (half the repeated region).
        prepend_bos: whether position 0 is a BOS token.

    Returns:
        ``[n_heads]`` mean attention from each second-half query position
        ``t`` to key position ``t - seq_len + 1``.
    """
    offset = 1 if prepend_bos else 0
    expected_len = 2 * seq_len + offset
    if pattern.shape[-1] != expected_len:
        raise ValueError(
            f"pattern length {pattern.shape[-1]} != expected {expected_len} "
            f"for seq_len={seq_len}, prepend_bos={prepend_bos}"
        )
    q_positions = torch.arange(seq_len + offset, 2 * seq_len + offset)
    k_positions = q_positions - seq_len + 1
    # [batch, n_heads, len(q_positions)]
    stripe = pattern[:, :, q_positions, k_positions]
    return stripe.mean(dim=(0, 2))


@torch.no_grad()
def induction_scores(
    model,
    seq_len: int = 32,
    n_seqs: int = 10,
    seed: int = 0,
    prepend_bos: bool = True,
) -> InductionResult:
    """Score every head in ``model`` for induction behavior.

    Args:
        model: a ``transformer_lens.HookedTransformer``.
        seq_len: length of the random token block (total input length is
            ``2 * seq_len (+1 with BOS)``).
        n_seqs: number of independent random sequences (batch size).
        seed: torch RNG seed for the random tokens.
        prepend_bos: prepend the model's BOS token.

    Returns:
        :class:`InductionResult` with per-head scores and a ranked list.
    """
    torch.manual_seed(seed)
    rand = torch.randint(0, model.cfg.d_vocab, (n_seqs, seq_len))
    tokens = torch.cat([rand, rand], dim=1)
    if prepend_bos:
        bos_id = model.tokenizer.bos_token_id
        if bos_id is None:
            bos_id = 0
        bos = torch.full((n_seqs, 1), bos_id, dtype=torch.long)
        tokens = torch.cat([bos, tokens], dim=1)
    tokens = tokens.to(model.cfg.device)

    _, cache = model.run_with_cache(
        tokens, names_filter=lambda name: name.endswith("pattern")
    )

    n_layers = model.cfg.n_layers
    scores = torch.zeros(n_layers, model.cfg.n_heads)
    for layer in range(n_layers):
        pattern = cache["pattern", layer]  # [batch, n_heads, q, k]
        scores[layer] = score_induction_from_pattern(
            pattern, seq_len, prepend_bos=prepend_bos
        ).cpu()

    ranked = sorted(
        (
            (layer, head, scores[layer, head].item())
            for layer in range(n_layers)
            for head in range(model.cfg.n_heads)
        ),
        key=lambda t: t[2],
        reverse=True,
    )
    return InductionResult(scores=scores, ranked=ranked, seq_len=seq_len, n_seqs=n_seqs)
