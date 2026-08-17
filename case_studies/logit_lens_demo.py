"""Demo: logit-lens trajectory for a factual-recall prompt on GPT-2 small.

Tracks the logit and rank of " Paris" across layers for the prompt
"The Eiffel Tower is in the city of".

Writes:
    results/logit_lens_paris_gpt2.json
    results/figures/logit_lens_paris_gpt2.png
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

from circuit_lens import logit_lens, plot_logit_lens_trajectory  # noqa: E402

SEED = 0
MODEL_NAME = "gpt2"
PROMPT = "The Eiffel Tower is in the city of"
TARGET = " Paris"


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    from transformer_lens import HookedTransformer

    print(f"Loading {MODEL_NAME} ...")
    model = HookedTransformer.from_pretrained(MODEL_NAME)
    model.eval()

    t0 = time.time()
    res = logit_lens(model, PROMPT, target=TARGET, top_k=3)
    runtime = time.time() - t0

    print(f"\nLogit lens for {PROMPT!r}, tracking {TARGET!r}:\n")
    print(f"{'point':>12}  {'top-1':>12}  {'logit':>7}  {'rank':>5}")
    for i, name in enumerate(res.layer_names):
        print(f"{name:>12}  {res.top_tokens[i][0]!r:>12}  "
              f"{res.target_logit[i].item():>7.2f}  "
              f"{res.target_rank[i].item() + 1:>5}")

    fig_path = ROOT / "results" / "figures" / "logit_lens_paris_gpt2.png"
    plot_logit_lens_trajectory(
        res, fig_path, title=f"Logit lens: {PROMPT!r} $\\rightarrow$ {TARGET!r}"
    )
    print(f"\nFigure saved to {fig_path}")

    out = {
        "config": {"model": MODEL_NAME, "prompt": PROMPT, "target": TARGET,
                   "top_k": 3, "seed": SEED},
        "metrics": {
            "layer_names": res.layer_names,
            "top_tokens": res.top_tokens,
            "target_logit": [v.item() for v in res.target_logit],
            "target_rank_1_indexed": [v.item() + 1 for v in res.target_rank],
        },
        "runtime_seconds": runtime,
        "date": datetime.now(timezone.utc).isoformat(),
    }
    json_path = ROOT / "results" / "logit_lens_paris_gpt2.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(out, indent=2))
    print(f"Results saved to {json_path} (runtime {runtime:.1f}s)")


if __name__ == "__main__":
    main()
