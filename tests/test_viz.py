import numpy as np
import pytest
import torch

from circuit_lens import (
    plot_head_grid,
    plot_logit_lens_trajectory,
    plot_patching_heatmap,
)
from circuit_lens.logit_lens import LogitLensResult


def test_patching_heatmap_saves_file(tmp_path):
    values = np.random.RandomState(0).randn(6, 8) * 0.5
    labels = [f"tok{i}" for i in range(8)]
    out = plot_patching_heatmap(values, labels, tmp_path / "patch.png")
    assert out.exists() and out.stat().st_size > 0


def test_patching_heatmap_label_mismatch_raises(tmp_path):
    with pytest.raises(ValueError):
        plot_patching_heatmap(np.zeros((2, 3)), ["a"], tmp_path / "x.png")


def test_head_grid_saves_file(tmp_path):
    values = torch.rand(12, 12)
    out = plot_head_grid(values, tmp_path / "sub" / "grid.png", annotate_top=3)
    assert out.exists() and out.stat().st_size > 0


def test_logit_lens_trajectory_saves_file(tmp_path):
    n = 5
    res = LogitLensResult(
        layer_names=[f"{i}_pre" for i in range(n - 1)] + ["final_post"],
        top_tokens=[[" a"]] * n,
        top_logits=torch.zeros(n, 1),
        target_token=" cat",
        target_logit=torch.linspace(-2, 8, n),
        target_rank=torch.tensor([900, 40, 7, 1, 0]),
    )
    out = plot_logit_lens_trajectory(res, tmp_path / "traj.png")
    assert out.exists() and out.stat().st_size > 0


def test_trajectory_without_target_raises(tmp_path):
    res = LogitLensResult(
        layer_names=["0_pre"], top_tokens=[[" a"]], top_logits=torch.zeros(1, 1)
    )
    with pytest.raises(ValueError):
        plot_logit_lens_trajectory(res, tmp_path / "no.png")
