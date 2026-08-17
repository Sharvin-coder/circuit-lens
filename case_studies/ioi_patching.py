"""Case study: Indirect Object Identification (IOI) activation patching.

Clean prompt:      "When Mary and John went to the store, John gave a drink to"
                   -> answer " Mary"
Corrupted prompt:  same but with the second name-mention swapped
                   ("... Mary gave a drink to"), which flips the answer.

We patch clean activations into the corrupted run and measure the recovered
logit difference (answer - wrong) as a fraction of (clean - corrupted):
(a) per attention head at the z output (all positions), and
(b) per layer x position at the residual stream.

Known result to compare against: name-mover heads around L9H9, L9H6, L10H0
(Wang et al. 2022, arXiv:2211.00593).

Writes:
    results/ioi_patching_gpt2.json
    results/figures/ioi_head_patching_gpt2.png
    results/figures/ioi_resid_patching_gpt2.png
"""

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from circuit_lens import (  # noqa: E402
    patch_attn_head_z,
    patch_residual_stream,
    plot_head_grid,
    plot_patching_heatmap,
)

SEED = 0
MODEL_NAME = "gpt2"

# (indirect object IO, subject S). All names must be single GPT-2 tokens
# with a leading space so every prompt has identical token length.
NAME_PAIRS = [
    ("Mary", "John"),
    ("Tom", "James"),
    ("Sarah", "Paul"),
    ("Anna", "Mark"),
    ("Kate", "David"),
    ("Alice", "Bob"),
    ("Emma", "Jack"),
    ("Laura", "Peter"),
]
TEMPLATE = "When {a} and {b} went to the store, {c} gave a drink to"


def build_dataset(model):
    """Return (clean_tokens, corrupted_tokens, answer_tokens, wrong_tokens, str_tokens)."""
    clean_prompts, corrupted_prompts, answers, wrongs = [], [], [], []
    for io, s in NAME_PAIRS:
        for tok in (f" {io}", f" {s}"):
            # raises if not a single token
            model.to_single_token(tok)
        clean_prompts.append(TEMPLATE.format(a=io, b=s, c=s))
        corrupted_prompts.append(TEMPLATE.format(a=io, b=s, c=io))
        answers.append(model.to_single_token(f" {io}"))
        wrongs.append(model.to_single_token(f" {s}"))

    clean_tokens = model.to_tokens(clean_prompts)
    corrupted_tokens = model.to_tokens(corrupted_prompts)
    assert clean_tokens.shape == corrupted_tokens.shape, "prompt lengths differ"
    # all prompts must be the same length (no padding), or positions don't align
    lengths = [len(model.to_tokens(p)[0]) for p in clean_prompts]
    assert len(set(lengths)) == 1, f"unequal prompt lengths: {lengths}"

    str_tokens = model.to_str_tokens(clean_prompts[0])
    return (
        clean_tokens,
        corrupted_tokens,
        torch.tensor(answers),
        torch.tensor(wrongs),
        str_tokens,
    )


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    from transformer_lens import HookedTransformer

    print(f"Loading {MODEL_NAME} ...")
    model = HookedTransformer.from_pretrained(MODEL_NAME)
    model.eval()

    clean_tokens, corrupted_tokens, answer_tokens, wrong_tokens, str_tokens = (
        build_dataset(model)
    )
    print(f"{clean_tokens.shape[0]} prompt pairs, {clean_tokens.shape[1]} tokens each")

    t0 = time.time()
    head_res = patch_attn_head_z(
        model, clean_tokens, corrupted_tokens, answer_tokens, wrong_tokens
    )
    t_head = time.time() - t0
    print(f"\nClean logit diff:     {head_res.clean_logit_diff:+.4f}")
    print(f"Corrupted logit diff: {head_res.corrupted_logit_diff:+.4f}")

    flat = [
        (l, h, head_res.recovery[l, h].item())
        for l in range(model.cfg.n_layers)
        for h in range(model.cfg.n_heads)
    ]
    flat.sort(key=lambda t: t[2], reverse=True)
    print(f"\nTop 10 heads by recovered logit-diff fraction (z patching, "
          f"{t_head:.0f}s):\n")
    print(f"{'rank':>4}  {'head':>6}  {'recovery':>9}")
    for i, (l, h, r) in enumerate(flat[:10], start=1):
        print(f"{i:>4}  L{l}H{h:<4}  {r:>9.4f}")

    t0 = time.time()
    resid_res = patch_residual_stream(
        model, clean_tokens, corrupted_tokens, answer_tokens, wrong_tokens
    )
    t_resid = time.time() - t0
    print(f"\nResidual-stream sweep done ({t_resid:.0f}s)")

    fig_dir = ROOT / "results" / "figures"
    head_fig = plot_head_grid(
        head_res.recovery,
        fig_dir / "ioi_head_patching_gpt2.png",
        title="IOI: per-head z patching, clean $\\rightarrow$ corrupted",
        cbar_label="Recovered logit diff (fraction)",
        cmap="RdBu_r",
        annotate_top=3,
    )
    resid_fig = plot_patching_heatmap(
        resid_res.recovery,
        str_tokens,
        fig_dir / "ioi_resid_patching_gpt2.png",
        title="IOI: residual-stream patching, clean $\\rightarrow$ corrupted",
    )
    print(f"Figures saved to {head_fig} and {resid_fig}")

    out = {
        "config": {
            "model": MODEL_NAME,
            "template": TEMPLATE,
            "name_pairs": NAME_PAIRS,
            "n_prompt_pairs": len(NAME_PAIRS),
            "n_tokens_per_prompt": clean_tokens.shape[1],
            "seed": SEED,
        },
        "metrics": {
            "clean_logit_diff": head_res.clean_logit_diff,
            "corrupted_logit_diff": head_res.corrupted_logit_diff,
            "top_10_heads_z_patching": [
                {"layer": l, "head": h, "recovery": r} for l, h, r in flat[:10]
            ],
            "head_z_recovery_layer_by_head": head_res.recovery.tolist(),
            "resid_recovery_layer_by_pos": resid_res.recovery.tolist(),
            "str_tokens": [str(t) for t in str_tokens],
        },
        "runtime_seconds": {"head_z": t_head, "resid": t_resid},
        "date": datetime.now(timezone.utc).isoformat(),
    }
    json_path = ROOT / "results" / "ioi_patching_gpt2.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(out, indent=2))
    print(f"Results saved to {json_path}")


if __name__ == "__main__":
    main()
