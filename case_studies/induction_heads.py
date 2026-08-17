"""Case study: find GPT-2 small's induction heads.

Feeds twice-repeated random token sequences to GPT-2 small and scores every
attention head by its mean attention on the induction stripe
(position t -> t - seq_len + 1 in the second half). Known result to compare
against: induction heads concentrate in layers 5-7 (e.g. L5H1, L5H5, L6H9,
L7H2, L7H10 are commonly reported).

Writes:
    results/induction_heads_gpt2.json
    results/figures/induction_heads_gpt2.png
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

from circuit_lens import induction_scores, plot_head_grid  # noqa: E402

SEED = 0
MODEL_NAME = "gpt2"
SEQ_LEN = 31  # total input = 2*31 + BOS = 63 tokens
N_SEQS = 20


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    from transformer_lens import HookedTransformer

    print(f"Loading {MODEL_NAME} ...")
    model = HookedTransformer.from_pretrained(MODEL_NAME)
    model.eval()

    t0 = time.time()
    result = induction_scores(
        model, seq_len=SEQ_LEN, n_seqs=N_SEQS, seed=SEED, prepend_bos=True
    )
    runtime = time.time() - t0

    print(f"\nTop 15 induction heads ({MODEL_NAME}, seq_len={SEQ_LEN}, "
          f"n_seqs={N_SEQS}, seed={SEED}):\n")
    print(f"{'rank':>4}  {'head':>6}  {'score':>7}")
    for i, (layer, head, score) in enumerate(result.ranked[:15], start=1):
        print(f"{i:>4}  L{layer}H{head:<4}  {score:>7.4f}")

    fig_path = ROOT / "results" / "figures" / "induction_heads_gpt2.png"
    plot_head_grid(
        result.scores,
        fig_path,
        title=f"Induction scores, {MODEL_NAME} (mean stripe attention)",
        cbar_label="Mean attention, pos $t \\rightarrow t - L + 1$ (second half)",
        cmap="Blues",
        annotate_top=5,
        vmin=0.0,
    )
    print(f"\nFigure saved to {fig_path}")

    out = {
        "config": {
            "model": MODEL_NAME,
            "seq_len": SEQ_LEN,
            "n_seqs": N_SEQS,
            "seed": SEED,
            "prepend_bos": True,
        },
        "metrics": {
            "top_15_heads": [
                {"layer": l, "head": h, "score": s}
                for l, h, s in result.ranked[:15]
            ],
            "scores_layer_by_head": result.scores.tolist(),
        },
        "runtime_seconds": runtime,
        "date": datetime.now(timezone.utc).isoformat(),
    }
    json_path = ROOT / "results" / "induction_heads_gpt2.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(out, indent=2))
    print(f"Results saved to {json_path} (runtime {runtime:.1f}s)")


if __name__ == "__main__":
    main()
