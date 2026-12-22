"""Figures for the project page (all self-made from this repo's outputs)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .graph_features import OUT_DIR
from .similarity_test import feature_distance, preference_distance
from .graph_features import FULL

FIG_DIR = OUT_DIR / "figures"
ORDER = ["random", "global", "knn_randnbr", "knn_size", "knn_undirected", "knn_directed", "knn_full"]


def budget_curve(loo: pd.DataFrame, tag: str):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for m in ORDER:
        sub = loo[loo.method == m]
        ks = [1, 5, 10, 20]
        ax.plot(ks, [sub[f"best@{k}_pct"].mean() for k in ks], marker="o", label=m)
    ax.set_xlabel("ABC runs allowed (top-K recommendations)")
    ax.set_ylabel("best percentile found (lower = better)")
    ax.set_title("Leave-one-design-out, mean over designs")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"budget_curve_{tag}.png", dpi=150)
    plt.close(fig)


def per_design_heatmap(loo: pd.DataFrame, tag: str, metric: str = "best@5_pct"):
    piv = loo.pivot(index="design", columns="method", values=metric)[ORDER]
    fig, ax = plt.subplots(figsize=(7, 9))
    im = ax.imshow(piv.to_numpy(), cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(len(ORDER)), ORDER, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(piv)), piv.index, fontsize=8)
    fig.colorbar(im, label=f"{metric} (lower = better)")
    ax.set_title(f"Per-design {metric}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"per_design_{metric.replace('@', 'at')}_{tag}.png", dpi=150)
    plt.close(fig)


def mantel_scatter(X: pd.DataFrame, Y: np.ndarray, mantel: pd.DataFrame, tag: str):
    Df, Dp = feature_distance(X, FULL), preference_distance(Y)
    iu = np.triu_indices(len(X), 1)
    r = mantel.set_index("features").loc["full"]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.scatter(Df[iu], Dp[iu], s=10, alpha=0.6)
    ax.set_xlabel("graph-feature distance (full)")
    ax.set_ylabel("recipe-preference distance (1 - Spearman)")
    ax.set_title(f"Mantel r = {r.mantel_r:.3f}, p = {r.p_value:.4f}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"mantel_scatter_{tag}.png", dpi=150)
    plt.close(fig)


def make_all(loo, mantel, X, Y, tag):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    budget_curve(loo, tag)
    per_design_heatmap(loo, tag)
    mantel_scatter(X, Y, mantel, tag)
