"""Run every experiment and write CSVs + figures to outputs/.

    python -m graphrec.run_all                 # default: target=and, k=5
    python -m graphrec.run_all --target delay --k 3
    python -m graphrec.run_all --quick         # fewer permutations, for testing
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from . import plots
from .graph_features import OUT_DIR, compute_all
from .recommend import TARGETS, Context, fixed_split, leave_one_design_out, outcome_matrix
from .similarity_test import run as run_mantel

METRIC_COLS = ["best@1_pct", "best@5_pct", "best@10_pct", "best@20_pct", "spearman"]
METHOD_ORDER = ["random", "global", "knn_randnbr", "knn_size", "knn_undirected",
                "knn_directed", "knn_full", "oracle"]


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    s = df.groupby("method")[METRIC_COLS].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    return s.reindex([m for m in METHOD_ORDER if m in s.index])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", choices=list(TARGETS), default="and")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--recompute-features", action="store_true")
    args = ap.parse_args(argv)

    X = compute_all(force=args.recompute_features)
    designs = list(X.index)
    ctx = Context(X=X, Y=outcome_matrix(designs, args.target), designs=designs)
    tag = f"{args.target}_k{args.k}"
    OUT_DIR.mkdir(exist_ok=True)

    # 1) main experiment: leave-one-design-out over all 27 designs
    loo = leave_one_design_out(ctx, args.k)
    loo.to_csv(OUT_DIR / f"loo_{tag}.csv", index=False)
    loo_sum = summarize(loo)
    loo_sum.to_csv(OUT_DIR / f"loo_summary_{tag}.csv")

    # 2) course split set2 (held-out designs): neighbours only from train+val designs
    test = sorted(pd.read_csv("openabc_data/splits/set2/test.csv")["design"].unique())
    train = [d for d in designs if d not in test]
    s2 = fixed_split(ctx, train, test, args.k)
    s2.to_csv(OUT_DIR / f"set2_{tag}.csv", index=False)
    s2_sum = summarize(s2)
    s2_sum.to_csv(OUT_DIR / f"set2_summary_{tag}.csv")

    # 3) hypothesis test: graph similarity vs recipe-preference similarity
    mantel = run_mantel(X, ctx.Y, perms=999 if args.quick else 9999)
    mantel.to_csv(OUT_DIR / f"mantel_{args.target}.csv", index=False)

    plots.make_all(loo, mantel, X, ctx.Y, tag)

    pd.set_option("display.width", 160)
    cols = [c for c in loo_sum.columns if c.endswith("_mean")]
    print(f"\n=== Leave-one-design-out ({len(designs)} designs), target={args.target}, k={args.k} ===")
    print(loo_sum[cols].round(2).to_string())
    print(f"\n=== set2 held-out designs ({len(test)}) ===")
    print(s2_sum[cols].round(2).to_string())
    print("\n=== Mantel test: graph distance vs recipe-preference distance ===")
    print(mantel.round(4).to_string(index=False))
    (OUT_DIR / f"run_config_{tag}.json").write_text(json.dumps(vars(args), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
