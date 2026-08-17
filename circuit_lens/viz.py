"""Figures for circuit-lens results.

Style contract: restrained and professional. Colorblind-safe colormaps only
(RdBu_r for signed patching results, Blues for non-negative scores), labeled
axes and colorbars, no chartjunk. All figures are saved as 200-dpi PNGs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

_FONT = {"axes.labelsize": 10, "axes.titlesize": 11, "xtick.labelsize": 8,
         "ytick.labelsize": 8, "font.family": "sans-serif"}


def _to_numpy(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=float)


def _save(fig, save_path) -> Path:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    return save_path


def plot_patching_heatmap(
    recovery,
    token_labels: Sequence[str],
    save_path,
    title: str = "Residual-stream activation patching",
    cbar_label: str = "Recovered logit diff (fraction of clean $-$ corrupted)",
) -> Path:
    """Layer x position heatmap of patching recovery fractions.

    Args:
        recovery: ``[n_layers, seq_len]`` array/tensor of recovery fractions.
        token_labels: the ``seq_len`` token strings for the x axis.
        save_path: output PNG path (directories are created).

    Returns:
        The saved file path.
    """
    values = _to_numpy(recovery)
    n_layers, seq_len = values.shape
    if len(token_labels) != seq_len:
        raise ValueError("token_labels length must equal recovery.shape[1]")

    vmax = max(np.abs(values).max(), 1e-9)
    with plt.rc_context(_FONT):
        fig, ax = plt.subplots(figsize=(0.42 * seq_len + 2.2, 0.30 * n_layers + 1.6))
        im = ax.imshow(values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(seq_len))
        ax.set_xticklabels([repr(t)[1:-1] for t in token_labels], rotation=60,
                           ha="right", rotation_mode="anchor")
        ax.set_yticks(range(n_layers))
        ax.set_yticklabels(range(n_layers))
        ax.set_xlabel("Token position (clean prompt)")
        ax.set_ylabel("Layer (resid_pre)")
        ax.set_title(title)
        cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        cbar.set_label(cbar_label, fontsize=8)
        cbar.ax.tick_params(labelsize=8)
    return _save(fig, save_path)


def plot_head_grid(
    scores,
    save_path,
    title: str = "Per-head scores",
    cbar_label: str = "Score",
    cmap: str = "Blues",
    annotate_top: int = 0,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> Path:
    """Layer x head heatmap (e.g. induction scores or per-head patching).

    Args:
        scores: ``[n_layers, n_heads]`` array/tensor.
        annotate_top: if > 0, label the top-N cells as ``LxHy``.
        cmap: "Blues" for non-negative scores; use "RdBu_r" (with symmetric
            vmin/vmax) for signed values.

    Returns:
        The saved file path.
    """
    values = _to_numpy(scores)
    n_layers, n_heads = values.shape
    if cmap == "RdBu_r" and vmin is None and vmax is None:
        vmax = max(np.abs(values).max(), 1e-9)
        vmin = -vmax
    with plt.rc_context(_FONT):
        fig, ax = plt.subplots(figsize=(0.45 * n_heads + 2.0, 0.42 * n_layers + 1.5))
        im = ax.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(n_heads))
        ax.set_xticklabels(range(n_heads))
        ax.set_yticks(range(n_layers))
        ax.set_yticklabels(range(n_layers))
        ax.set_xlabel("Head")
        ax.set_ylabel("Layer")
        ax.set_title(title)
        if annotate_top > 0:
            flat = np.argsort(values, axis=None)[::-1][:annotate_top]
            for f in flat:
                layer, head = np.unravel_index(f, values.shape)
                ax.text(head, layer, f"L{layer}H{head}", ha="center", va="center",
                        fontsize=6.5, color="white" if cmap == "Blues" else "black")
        cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        cbar.set_label(cbar_label, fontsize=8)
        cbar.ax.tick_params(labelsize=8)
    return _save(fig, save_path)


def plot_logit_lens_trajectory(
    result,
    save_path,
    title: str = "Logit lens",
) -> Path:
    """Two-panel line plot: target-token logit and rank across layers.

    Args:
        result: a :class:`circuit_lens.logit_lens.LogitLensResult` with a
            tracked target token.

    Returns:
        The saved file path.
    """
    if result.target_logit is None:
        raise ValueError("result has no target token trajectory to plot")
    logits = _to_numpy(result.target_logit)
    ranks = _to_numpy(result.target_rank)
    x = np.arange(len(logits))

    with plt.rc_context(_FONT):
        fig, axes = plt.subplots(2, 1, figsize=(6.4, 4.6), sharex=True)
        axes[0].plot(x, logits, color="#1f4e79", marker="o", markersize=3.5, lw=1.4)
        axes[0].set_ylabel(f"Logit of {result.target_token!r}")
        axes[0].set_title(title)

        axes[1].plot(x, ranks + 1, color="#8c2d2d", marker="o", markersize=3.5, lw=1.4)
        axes[1].set_yscale("log")
        axes[1].set_ylabel(f"Rank of {result.target_token!r} (1 = top)")
        axes[1].set_xlabel("Decoded point (0 = embeddings, then output of each block)")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(result.layer_names, rotation=60, ha="right",
                                rotation_mode="anchor", fontsize=7)
        for ax in axes:
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", lw=0.4, alpha=0.35)
    return _save(fig, save_path)
