"""Initial-AIG graph structure and post-synthesis Area / Delay (team design, RQ1-RQ3).

Hypotheses
  H1  Initial-AIG graph features can predict synthesis quality      -> Model B (Graph-only)
  H2  Graph + Recipe predicts better than either alone              -> A vs C, B vs C
  H3  Different graph features matter differently for Area / Delay  -> importance + ablation

Models (same learner for all: StandardScaler + Ridge, alpha chosen by GroupKFold;
target = log QoR)
  A   Recipe-only     : one-hot of the 20 operations (20 x 7 = 140 dims)
  B   Graph-only      : 12 graph features of the initial AIG
  C   Graph + Recipe  : 12 + 140 = 152 dims (main model)
  C-path / C-fanout   : C without the path / fan-out feature category
  C-designID (control, Set 1 only): recipe + one-hot design identity instead of graph
      features. On seen designs, graph features also act as a design "fingerprint";
      this control shows how much of C's gain is identity rather than structure.

Controlled experiments (changed / fixed)
  E1  A vs C       : add graph features   | recipe, learner, split fixed   (main)
  E2  B vs C       : add recipe features  | graph, learner, split fixed    (main)
  E3  C vs C-path  : remove path features | other inputs fixed
  E4  C vs C-fanout: remove fan-out feats | other inputs fixed

Splits (course files in openabc_data/splits/)
  set1 : 27 designs x 1000 recipes train(+val) -> same 27 designs x 500 unseen recipes
         "new recipes on known circuits"
  set2 : 18 designs x 1500 train(+val)          -> 9 unseen designs x 1500
         "generalization to unseen circuits"
  loo  : (optional, --loo) leave-one-design-out over all 27 designs; a more stable
         version of set2 because set2 has only 9 test designs

Metrics on the test samples
  r2, mae_log                : all test samples, log scale
  between_design_r2          : per-design mean prediction vs per-design mean truth
                               (set2/loo only; in set1 every design is in training)
  within_design_spearman     : mean over designs of Spearman(pred, truth) across recipes
                               = can the model rank recipes for a given circuit?
                               (Model B is constant within a design -> 0 by construction)

Also written (exploratory, design level, n = 27): Spearman and size-controlled partial
Spearman of each feature with median Area / Delay; Model B standardized coefficients;
single-feature gain over a size-only model.

Run:  python -m graphrec.rq_study          (set1 + set2, about 1 minute)
      python -m graphrec.rq_study --loo    (adds leave-one-design-out, several minutes)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr
from scipy.stats import t as student_t
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset_tools.data import load_recipe_table, load_synthesis_statistics
from .graph_features import OUT_DIR, compute_all

RQ_DIR = OUT_DIR / "rq"
FIG_DIR = RQ_DIR / "figures"
SPLITS_DIR = Path(__file__).resolve().parent.parent / "openabc_data" / "splits"
STAT_IDX = {"area": 3, "delay": 4}
TARGETS = ("area", "delay")

# The 12 graph features, by graph-theory category.
FEATURES = {
    "log_nodes": ("size", "Node count (log)"),
    "log_edges": ("size", "Edge count (log)"),
    "log_and": ("size", "Internal (AND) count (log)"),
    "internal_ratio": ("size", "Internal ratio"),
    "log_depth": ("path", "Longest path (log)"),
    "depth_p50_log": ("path", "Depth P50 (log)"),
    "depth_p95_log": ("path", "Depth P95 (log)"),
    "fanout_mean_log": ("fanout", "Fan-out mean (log)"),
    "fanout_std_log": ("fanout", "Fan-out std (log)"),
    "fanout_max_log": ("fanout", "Fan-out max (log)"),
    "fanout_gini": ("fanout", "Fan-out Gini"),
    "ninv_ratio": ("inversion", "NINV ratio"),
}
ALL_FEATS = list(FEATURES)
SIZE_BASE = "log_and"
CAT_COLOR = {"size": "tab:blue", "path": "tab:red", "fanout": "tab:green", "inversion": "tab:purple"}


def add_derived(X: pd.DataFrame) -> pd.DataFrame:
    """Log-transform heavy-tailed fan-out statistics.

    NOTE (disclosed): the first run used raw fan-out mean / std. The 9 set2 test
    designs are the 9 largest circuits, their raw fan-out std lies up to 10 training
    standard deviations away, and the linear model extrapolated wildly (Delay R² = -28).
    Log scale, as already used for counts / max fan-out, was adopted after that failure.
    """
    X = X.copy()
    X["fanout_mean_log"] = np.log(X["fanout_mean"])
    X["fanout_std_log"] = np.log1p(X["fanout_std"])
    return X


def feats_without(cat):
    return [f for f in ALL_FEATS if FEATURES[f][0] != cat]


# model name -> (use recipe, graph features or None, use design one-hot)
MODELS = {
    "A_recipe_only": (True, None, False),
    "B_graph_only": (False, ALL_FEATS, False),
    "C_graph_recipe": (True, ALL_FEATS, False),
    "C_minus_path": (True, feats_without("path"), False),
    "C_minus_fanout": (True, feats_without("fanout"), False),
    "C_designID": (True, None, True),
}
EXPERIMENTS = [  # id, baseline, compared model, what changes
    ("E1", "A_recipe_only", "C_graph_recipe", "add graph features"),
    ("E2", "B_graph_only", "C_graph_recipe", "add recipe features"),
    ("E3", "C_minus_path", "C_graph_recipe", "add path features"),
    ("E4", "C_minus_fanout", "C_graph_recipe", "add fan-out features"),
]


ALPHAS = np.logspace(-3, 5, 9)


def ridge():
    """Design-level models (one row per design): RidgeCV's built-in LOO is fine here."""
    return make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))


def fit_grouped(A, y, groups):
    """Sample-level models: choose alpha by GroupKFold so validation mimics the test split.

    Samples of the same design share identical graph features; plain sample-level CV
    would let a design appear in both CV-train and CV-validation, pick a too-small
    alpha and overfit the graph coefficients (seen as R² << 0 on unseen designs).
    groups = design for set2 / loo, syn_id (recipe) for set1.
    """
    gs = GridSearchCV(make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": ALPHAS},
                      cv=GroupKFold(n_splits=5), scoring="neg_mean_squared_error", n_jobs=-1)
    return gs.fit(A, y, groups=groups).best_estimator_


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def recipe_onehot() -> np.ndarray:
    R = load_recipe_table().numpy()
    onehot = np.zeros((R.shape[0], R.shape[1] * 7))
    for pos in range(R.shape[1]):
        onehot[np.arange(R.shape[0]), pos * 7 + R[:, pos]] = 1
    return onehot                                     # [1500, 140]


def all_samples(designs) -> pd.DataFrame:
    S = load_synthesis_statistics()
    df = pd.DataFrame([(d, s) for d in designs for s in range(1500)], columns=["design", "syn_id"])
    for t in TARGETS:
        df[t] = np.concatenate([np.log(np.asarray(S[d][STAT_IDX[t]], float)) for d in designs])
    return df


def course_split(S: pd.DataFrame, name: str):
    keys = lambda f: pd.read_csv(SPLITS_DIR / name / f)[["design", "syn_id"]]
    train = pd.concat([keys("train.csv"), keys("val.csv")]).merge(S, on=["design", "syn_id"])
    test = keys("test.csv").merge(S, on=["design", "syn_id"])
    if name == "set1":
        assert not set(train.syn_id) & set(test.syn_id), "set1 must hold out recipes"
    else:
        assert not set(train.design) & set(test.design), "set2 must hold out designs"
    return train.reset_index(drop=True), test.reset_index(drop=True)


class Design:
    def __init__(self, X, designs):
        self.X, self.R = X, recipe_onehot()
        self.design_idx = {d: i for i, d in enumerate(designs)}

    def matrix(self, df, model):
        use_r, feats, use_id = MODELS[model]
        parts = []
        if use_r:
            parts.append(self.R[df.syn_id.to_numpy()])
        if feats:
            parts.append(self.X.loc[df.design, feats].to_numpy(float))
        if use_id:
            oh = np.zeros((len(df), len(self.design_idx)))
            oh[np.arange(len(df)), df.design.map(self.design_idx).to_numpy()] = 1
            parts.append(oh)
        return np.hstack(parts)


def metrics(test: pd.DataFrame, t: str, p: np.ndarray, between: bool):
    y = test[t].to_numpy()
    groups = test.groupby("design", sort=False).indices
    within = [spearmanr(p[g], y[g]).statistic if np.std(p[g]) > 1e-12 else 0.0 for g in groups.values()]
    out = {"r2": r2_score(y, p), "mae_log": mean_absolute_error(y, p),
           "within_design_spearman": float(np.mean(within)), "between_design_r2": np.nan}
    if between:
        out["between_design_r2"] = r2_score([y[g].mean() for g in groups.values()],
                                            [p[g].mean() for g in groups.values()])
    return out


def run_split(dm: Design, train, test, protocol):
    rows = []
    for t in TARGETS:
        for model in MODELS:
            if model == "C_designID" and protocol != "set1":
                continue  # unseen designs have no identity to look up
            groups = train.syn_id if protocol == "set1" else train.design
            m = fit_grouped(dm.matrix(train, model), train[t].to_numpy(), groups.to_numpy())
            p = m.predict(dm.matrix(test, model))
            rows.append({"protocol": protocol, "target": t, "model": model,
                         **metrics(test, t, p, between=protocol != "set1")})
    return rows


def run_loo(dm: Design, S):
    rows = []
    designs = list(dict.fromkeys(S.design))
    for t in TARGETS:
        for model in MODELS:
            if model == "C_designID":
                continue
            p = np.empty(len(S))
            for d in designs:
                te = (S.design == d).to_numpy()
                m = fit_grouped(dm.matrix(S[~te], model), S.loc[~te, t].to_numpy(),
                                S.design[~te].to_numpy())
                p[te] = m.predict(dm.matrix(S[te], model))
            rows.append({"protocol": "loo", "target": t, "model": model, **metrics(S, t, p, True)})
            print(f"  loo {t:<5s} {model} done")
    return rows


def experiments_table(res: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (proto, t), g in res.groupby(["protocol", "target"], sort=False):
        g = g.set_index("model")
        for eid, base, comp, change in EXPERIMENTS:
            row = {"experiment": eid, "protocol": proto, "target": t, "change": change,
                   "baseline": base, "compared": comp}
            for mtr in ("r2", "mae_log", "between_design_r2", "within_design_spearman"):
                row[f"{mtr}_baseline"] = g.loc[base, mtr]
                row[f"{mtr}_compared"] = g.loc[comp, mtr]
                row[f"delta_{mtr}"] = g.loc[comp, mtr] - g.loc[base, mtr]
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# exploratory design-level analysis (n = 27)
# --------------------------------------------------------------------------- #
def partial_spearman(y, x, z):
    ry, rx, rz = rankdata(y), rankdata(x), rankdata(z)
    Z = np.c_[np.ones(len(rz)), rz]
    res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    r = pearsonr(res(ry), res(rx))[0]
    df = len(rz) - 3                       # n - k - 2 with k = 1 control (pearsonr's p assumes n - 2)
    return r, 2 * student_t.sf(abs(r) * np.sqrt(df / (1 - r * r)), df)


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out


def loo_design_predict(A, y):
    p = np.empty(len(y))
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        p[i] = ridge().fit(A[tr], y[tr]).predict(A[i:i + 1])[0]
    return p


def design_level(X: pd.DataFrame):
    S = load_synthesis_statistics()
    T = pd.DataFrame({t: [np.log(np.median(S[d][STAT_IDX[t]])) for d in X.index] for t in TARGETS},
                     index=X.index)
    rows = []
    for t in TARGETS:
        y = T[t].to_numpy()
        r2_size = r2_score(y, loo_design_predict(X[[SIZE_BASE]].to_numpy(float), y))
        coef = ridge().fit(X[ALL_FEATS].to_numpy(float), y)[-1].coef_
        for f, c in zip(ALL_FEATS, coef):
            r, p = spearmanr(X[f], y)
            pr, pp = (np.nan, np.nan) if f == SIZE_BASE else partial_spearman(y, X[f], X[SIZE_BASE])
            gain = 0.0 if f == SIZE_BASE else \
                r2_score(y, loo_design_predict(X[[SIZE_BASE, f]].to_numpy(float), y)) - r2_size
            rows.append({"target": t, "feature": f, "category": FEATURES[f][0], "label": FEATURES[f][1],
                         "spearman": r, "p": p, "partial_given_size": pr, "partial_p": pp,
                         "modelB_std_coef": c, "modelB_coef_share": abs(c) / np.abs(coef).sum(),
                         "gain_over_size_loo_r2": gain, "size_only_loo_r2": r2_size})
    df = pd.DataFrame(rows)
    df["partial_q_bh"] = np.nan
    for t in TARGETS:
        m = (df.target == t) & df.partial_p.notna()
        df.loc[m, "partial_q_bh"] = bh(df.loc[m, "partial_p"])
    return df, T


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def figures(res, exp, feat, X, T):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    labels = [FEATURES[f][1] for f in ALL_FEATS]

    # model comparison per split
    protos = list(dict.fromkeys(res.protocol))
    order = [m for m in MODELS]
    fig, axes = plt.subplots(len(TARGETS), 2, figsize=(12, 7))
    for i, t in enumerate(TARGETS):
        for j, mtr in enumerate(["r2", "within_design_spearman"]):
            ax = axes[i, j]
            sub = res[res.target == t].pivot(index="model", columns="protocol", values=mtr)
            sub = sub.reindex([m for m in order if m in sub.index])[protos]
            sub.clip(lower=-1).plot.bar(ax=ax, rot=25, fontsize=7)
            ax.set_title(f"{t}: {mtr} (clipped at -1)", fontsize=9)
            ax.axhline(0, color="k", lw=0.5)
            ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "models_by_split.png", dpi=150)
    plt.close(fig)

    # E1-E4 deltas
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(11, 4), sharey=False)
    for ax, t in zip(axes, TARGETS):
        sub = exp[exp.target == t].pivot(index="experiment", columns="protocol", values="delta_r2")[protos]
        sub.clip(-2, 2).plot.bar(ax=ax, rot=0)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"{t}: R² gain of the compared model (clipped ±2)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "experiments_delta_r2.png", dpi=150)
    plt.close(fig)

    # correlation heatmap
    fig, axes = plt.subplots(1, 2, figsize=(9, 5.5), sharey=True)
    for ax, col, title in zip(axes, ["spearman", "partial_given_size"],
                              ["Spearman", "Partial Spearman | log(#AND)"]):
        M = feat.pivot(index="feature", columns="target", values=col).loc[ALL_FEATS, list(TARGETS)].to_numpy()
        im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(2), ["Area", "Delay"])
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        for (a, b), v in np.ndenumerate(M):
            if not np.isnan(v):
                ax.text(b, a, f"{v:.2f}", ha="center", va="center", fontsize=7)
        ax.set_title(title)
    fig.colorbar(im, ax=axes, shrink=0.6)
    fig.suptitle("Initial-AIG features vs median post-synthesis QoR (n = 27 designs)")
    fig.savefig(FIG_DIR / "feature_correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # per-feature importance (Model B coefficients) and gain over size
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True)
    for j, t in enumerate(TARGETS):
        s = feat[feat.target == t]
        cols = [CAT_COLOR[c] for c in s.category]
        axes[0, j].barh(s.label, s.modelB_coef_share, color=cols)
        axes[0, j].set_title(f"{t}: Model B |standardized coef| share", fontsize=9)
        axes[1, j].barh(s.label, s.gain_over_size_loo_r2, color=cols)
        axes[1, j].axvline(0, color="k", lw=0.5)
        axes[1, j].set_title(f"{t}: LOO R² gain when added to #AND (size-only R² = "
                             f"{s.size_only_loo_r2.iloc[0]:.3f})", fontsize=9)
    axes[0, 0].invert_yaxis()
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in CAT_COLOR.values()]
    fig.legend(handles, CAT_COLOR.keys(), loc="lower center", ncol=4, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)

    # depth vs delay coloured by size
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sc = ax.scatter(X["log_depth"], T["delay"], c=X["log_and"], cmap="viridis")
    for d in X.index:
        ax.annotate(d, (X.loc[d, "log_depth"], T.loc[d, "delay"]), fontsize=6)
    fig.colorbar(sc, label="log(#AND)  (size)")
    ax.set_xlabel("log(1 + longest path of initial AIG)")
    ax.set_ylabel("log(median delay after synthesis)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "depth_vs_delay.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--loo", action="store_true", help="also run leave-one-design-out (slow)")
    args = ap.parse_args(argv)
    RQ_DIR.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)

    X = compute_all()
    if "depth_p95_log" not in X.columns:
        X = compute_all(force=True)
    X = add_derived(X)
    designs = list(X.index)
    S = all_samples(designs)
    dm = Design(X, designs)

    rows = []
    for name in ("set1", "set2"):
        tr, te = course_split(S, name)
        print(f"{name}: train {len(tr)} samples / {tr.design.nunique()} designs, "
              f"test {len(te)} samples / {te.design.nunique()} designs")
        rows += run_split(dm, tr, te, name)
    if args.loo:
        rows += run_loo(dm, S)
    res = pd.DataFrame(rows)
    res.to_csv(RQ_DIR / "models.csv", index=False)
    exp = experiments_table(res)
    exp.to_csv(RQ_DIR / "experiments_E1_E4.csv", index=False)
    feat, T = design_level(X)
    feat.to_csv(RQ_DIR / "feature_analysis_design_level.csv", index=False)

    print("\n=== Models A / B / C (+ ablations, control) ===")
    print(res.set_index(["protocol", "target", "model"]).round(3).to_string())
    print("\n=== Controlled experiments E1-E4 (compared - baseline) ===")
    print(exp[["experiment", "protocol", "target", "change", "delta_r2", "delta_mae_log",
               "delta_between_design_r2", "delta_within_design_spearman"]].round(3).to_string(index=False))
    print("\n=== Design-level feature analysis (n = 27) ===")
    print(feat.pivot(index="feature", columns="target",
                     values=["partial_given_size", "partial_q_bh", "modelB_coef_share",
                             "gain_over_size_loo_r2"]).loc[ALL_FEATS].round(3).to_string())

    figures(res, exp, feat, X, T)
    (RQ_DIR / "run_config.json").write_text(json.dumps(
        {"features": ALL_FEATS, "models": {k: [v[0], v[1], v[2]] for k, v in MODELS.items()},
         "experiments": EXPERIMENTS, "learner": "StandardScaler + Ridge, alpha in 1e-3..1e5 chosen by GroupKFold(5)",
         "target": "log(area), log(delay)", "loo": args.loo}, indent=2))
    print(f"\nwrote {RQ_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
