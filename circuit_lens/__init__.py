"""circuit-lens: a small mechanistic-interpretability toolkit built on TransformerLens.

Modules:
    logit_lens  -- decode the residual stream at every layer through the unembedding
    patching    -- activation patching over residual stream and attention head outputs
    induction   -- induction-head scoring on repeated random token sequences
    viz         -- restrained, publication-style figures for the above
"""

from circuit_lens.logit_lens import LogitLensResult, logit_lens
from circuit_lens.patching import (
    PatchingResult,
    logit_diff,
    patch_attn_head_z,
    patch_residual_stream,
    run_with_patch,
)
from circuit_lens.induction import (
    InductionResult,
    induction_scores,
    score_induction_from_pattern,
)
from circuit_lens.viz import (
    plot_head_grid,
    plot_logit_lens_trajectory,
    plot_patching_heatmap,
)

__version__ = "0.1.0"

__all__ = [
    "LogitLensResult",
    "logit_lens",
    "PatchingResult",
    "logit_diff",
    "patch_attn_head_z",
    "patch_residual_stream",
    "run_with_patch",
    "InductionResult",
    "induction_scores",
    "score_induction_from_pattern",
    "plot_head_grid",
    "plot_logit_lens_trajectory",
    "plot_patching_heatmap",
]
