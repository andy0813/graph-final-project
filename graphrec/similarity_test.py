"""Hypothesis test: are structurally similar circuits similar in recipe preference?

For every pair of designs (i, j):
  graph distance      = RMS distance of z-scored graph features (one feature group)
  preference distance = 1 - Spearman( outcomes_i over 1500 recipes, outcomes_j )

Mantel test: Spearman correlation between the two distance lists, with a
permutation p-value obtained by shuffling design labels of one matrix.
A positive, significant correlation supports the hypothesis.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .graph_features import FEATURE_GROUPS


def feature_distance(X: pd.DataFrame, feats: Sequence[str]) -> np.ndarray:
    A = X[list(feats)].to_numpy(float)
    sd = A.std(0)
    Z = (A - A.mean(0)) / np.where(sd > 1e-12, sd, 1.0)
    return np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).mean(-1))


def preference_distance(Y: np.ndarray) -> np.ndarray:
    rho = spearmanr(Y, axis=1).statistic
    return 1.0 - np.asarray(rho)


def mantel(D1: np.ndarray, D2: np.ndarray, perms: int = 9999, seed: int = 2026) -> Dict[str, float]:
    n = D1.shape[0]
    iu = np.triu_indices(n, 1)
    obs = spearmanr(D1[iu], D2[iu]).statistic
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(perms):
        p = rng.permutation(n)
        if spearmanr(D1[np.ix_(p, p)][iu], D2[iu]).statistic >= obs:
            hits += 1
    return {"mantel_r": float(obs), "p_value": (hits + 1) / (perms + 1), "pairs": len(iu[0])}


def run(X: pd.DataFrame, Y: np.ndarray, perms: int = 9999) -> pd.DataFrame:
    Dp = preference_distance(Y)
    rows = []
    for name, feats in FEATURE_GROUPS.items():
        rows.append({"features": name, **mantel(feature_distance(X, feats), Dp, perms)})
    return pd.DataFrame(rows)
