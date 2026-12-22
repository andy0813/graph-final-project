"""Graph-guided recipe recommendation: methods, baselines and ablations.

Task
----
For a held-out design d, recommend synthesis recipes (out of the 1500) WITHOUT
running ABC on d, using only (i) d's initial AIG and (ii) the recorded outcomes
of the other designs. Lower normalized outcome = better (e.g. fewer AND gates).

Method (graph kNN)
------------------
1. Describe each design by graph features (graph_features.py), z-scored with
   statistics of the *training* designs only.
2. Find the k training designs closest to d in feature space.
3. Score every recipe by the (inverse-distance weighted) mean of its normalized
   outcome on those neighbours; recommend recipes in ascending score order.

Baselines
---------
* random         : pick recipes uniformly at random (expected value, many draws)
* global         : mean outcome over ALL training designs (graph-free)
* knn_randnbr    : k RANDOM neighbours (same k, no graph) -> isolates the value
                   of choosing neighbours by graph structure
* oracle         : d's own best recipe (upper bound, percentile 0)

Ablations (feature groups, k fixed)
-----------------------------------
* knn_size vs knn_full          : does structure matter beyond graph size?
* knn_undirected / knn_directed / knn_full : do signal direction (paths, fan-in
  vs fan-out) and inverted edges add information?

Metrics per held-out design
---------------------------
* best@K_pct : percentile (0 = best of 1500, 100 = worst) of the best recipe
               among the top-K recommendations, i.e. "if we may run ABC K times"
* spearman   : rank correlation between recommended scores and true outcomes
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from dataset_tools.data import load_synthesis_statistics
from .graph_features import FEATURE_GROUPS

TARGETS = {"and": 0, "not_edges": 1, "longest_path": 2, "area": 3, "delay": 4}
BUDGETS = (1, 5, 10, 20)
SEEDS = (1, 2, 3)


def outcome_matrix(designs: Sequence[str], target: str = "and") -> np.ndarray:
    """[n_designs, 1500] per-design z-scored outcomes (lower is better)."""
    stats = load_synthesis_statistics()
    idx = TARGETS[target]
    Y = np.stack([np.asarray(stats[d][idx], dtype=np.float64) for d in designs])
    mu, sd = Y.mean(1, keepdims=True), Y.std(1, keepdims=True)
    return (Y - mu) / np.where(sd > 0, sd, 1.0)


def percentile_of(y_true: np.ndarray) -> np.ndarray:
    """Percentile rank of every recipe within one design (0 = best)."""
    return (rankdata(y_true, method="min") - 1) / (len(y_true) - 1) * 100


@dataclass
class Context:
    X: pd.DataFrame          # features, index = design
    Y: np.ndarray            # outcomes aligned with X.index
    designs: List[str]


def knn_scores(ctx: Context, test: str, train: Sequence[str], feats: Sequence[str],
               k: int, weighted: bool = True) -> np.ndarray:
    Xtr = ctx.X.loc[list(train), feats].to_numpy(float)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Z = (Xtr - mu) / sd
    z = (ctx.X.loc[test, feats].to_numpy(float) - mu) / sd
    dist = np.sqrt(((Z - z) ** 2).mean(1))      # RMS so groups of different size are comparable
    nn = np.argsort(dist)[:k]
    w = 1.0 / (dist[nn] + 1e-6) if weighted else np.ones(len(nn))
    rows = [ctx.designs.index(train[i]) for i in nn]
    return (w[:, None] * ctx.Y[rows]).sum(0) / w.sum()


def evaluate_scores(scores: np.ndarray, y_true: np.ndarray) -> Dict[str, float]:
    pct = percentile_of(y_true)
    order = np.argsort(scores, kind="stable")
    out = {f"best@{K}_pct": float(pct[order[:K]].min()) for K in BUDGETS}
    out["spearman"] = float(spearmanr(scores, y_true).statistic)
    return out


def random_baseline(y_true: np.ndarray, draws: int = 2000) -> Dict[str, float]:
    pct = percentile_of(y_true)
    out = {}
    for K in BUDGETS:
        vals = []
        for s in SEEDS:
            rng = np.random.default_rng(s)
            picks = np.stack([rng.choice(len(pct), K, replace=False) for _ in range(draws)])
            vals.append(pct[picks].min(1).mean())
        out[f"best@{K}_pct"] = float(np.mean(vals))
    out["spearman"] = 0.0
    return out


def random_neighbour_baseline(ctx: Context, test: str, train: Sequence[str], k: int,
                              draws: int = 200) -> Dict[str, float]:
    y = ctx.Y[ctx.designs.index(test)]
    res = []
    for s in SEEDS:
        rng = np.random.default_rng(1000 + s)
        for _ in range(draws // len(SEEDS)):
            rows = [ctx.designs.index(train[i]) for i in rng.choice(len(train), k, replace=False)]
            res.append(evaluate_scores(ctx.Y[rows].mean(0), y))
    return pd.DataFrame(res).mean().to_dict()


def evaluate_one(ctx: Context, test: str, train: Sequence[str], k: int) -> List[Dict]:
    y = ctx.Y[ctx.designs.index(test)]
    rows = []

    def add(method, metrics):
        rows.append({"design": test, "method": method, **metrics})

    add("random", random_baseline(y))
    rows_tr = [ctx.designs.index(t) for t in train]
    add("global", evaluate_scores(ctx.Y[rows_tr].mean(0), y))
    add("knn_randnbr", random_neighbour_baseline(ctx, test, train, k))
    for name, feats in FEATURE_GROUPS.items():
        add(f"knn_{name}", evaluate_scores(knn_scores(ctx, test, train, feats, k), y))
    add("oracle", evaluate_scores(y, y))
    return rows


def leave_one_design_out(ctx: Context, k: int) -> pd.DataFrame:
    rows = []
    for d in ctx.designs:
        train = [t for t in ctx.designs if t != d]
        rows += evaluate_one(ctx, d, train, k)
    return pd.DataFrame(rows)


def fixed_split(ctx: Context, train: Sequence[str], test: Sequence[str], k: int) -> pd.DataFrame:
    rows = []
    for d in test:
        rows += evaluate_one(ctx, d, list(train), k)
    return pd.DataFrame(rows)
