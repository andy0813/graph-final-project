"""Export the numbers shown on the project web page -> web/data.json.

Refits Models A / B / C on Set 2 with the same code as rq_study and stops if the scores
do not reproduce outputs/rq/models.csv, so the page cannot drift from the reported results.

Run:  python -m graphrec.rq_study && python -m graphrec.export_web && python -m graphrec.build_site
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from dataset_tools.data import load_recipe_table, load_synthesis_statistics
from .graph_features import compute_all
from .rq_study import (ALL_FEATS, FEATURES, RQ_DIR, STAT_IDX, TARGETS, Design, add_derived,
                       all_samples, course_split, fit_grouped, metrics)

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
SHOWN = {"A": "A_recipe_only", "B": "B_graph_only", "C": "C_graph_recipe"}


def main():
    X = add_derived(compute_all())
    designs = list(X.index)
    S, stats = all_samples(designs), load_synthesis_statistics()
    dm = Design(X, designs)
    train, test = course_split(S, "set2")
    test_designs = list(dict.fromkeys(test.design))
    ref = pd.read_csv(RQ_DIR / "models.csv").set_index(["protocol", "target", "model"])

    pred, per_circuit = {}, []
    for t in TARGETS:
        pred[t] = {}
        for key, model in SHOWN.items():
            m = fit_grouped(dm.matrix(train, model), train[t].to_numpy(), train.design.to_numpy())
            p = m.predict(dm.matrix(test, model))
            got = metrics(test, t, p, between=True)
            for k in ("r2", "mae_log", "within_design_spearman"):
                assert abs(got[k] - ref.loc[("set2", t, model), k]) < 1e-6, (t, model, k)
            # Linear + one-hot => prediction = design term + recipe term (exactly).
            P = pd.Series(p, index=pd.MultiIndex.from_frame(test[["design", "syn_id"]])).unstack()
            P = P.loc[test_designs, range(1500)].to_numpy()
            g, r = P.mean(axis=1), P[0] - P[0].mean()
            assert np.abs(P - g[:, None] - r[None, :]).max() < 1e-8
            pred[t][key] = {"design": g.round(5).tolist(), "recipe": r.round(5).tolist()}
            if key == "C":
                for d in test_designs:
                    sel = (test.design == d).to_numpy()
                    one = metrics(test[sel], t, p[sel], between=False)
                    per_circuit.append({"target": t, "design": d,
                                        "actual": float(np.exp(test.loc[sel, t].mean())),
                                        "pred": float(np.exp(p[sel].mean())),
                                        "rho": one["within_design_spearman"]})

    # How much does each single test circuit drive Model C's between-design R2? (exploratory, n = 9)
    r2 = lambda y, q: float(1 - ((y - q) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    for t in TARGETS:
        rows = [r for r in per_circuit if r["target"] == t]
        y, q = (np.log([r[k] for r in rows]) for k in ("actual", "pred"))
        err = (y - q) ** 2
        for i, r in enumerate(rows):
            r["error_share"] = float(err[i] / err.sum())
            r["between_r2_without"] = r2(np.delete(y, i), np.delete(q, i))

    feat = pd.read_csv(RQ_DIR / "feature_analysis_design_level.csv")
    tr_d = [d for d in designs if d not in test_designs]
    z = lambda c: float(((X.loc[test_designs, c] - X.loc[tr_d, c].mean()) / X.loc[tr_d, c].std(ddof=0)).max())
    cv = {t: float(np.median([np.std(stats[d][STAT_IDX[t]]) / np.mean(stats[d][STAT_IDX[t]]) for d in designs]))
          for t in TARGETS}
    out = {
        "models": json.loads(pd.read_csv(RQ_DIR / "models.csv").to_json(orient="records")),
        "experiments": json.loads(pd.read_csv(RQ_DIR / "experiments_E1_E4.csv").to_json(orient="records")),
        "features": json.loads(feat.to_json(orient="records")),
        "feature_names": {f: FEATURES[f][1] for f in ALL_FEATS},
        "circuits": [{"name": d, "test": d in test_designs, "nodes": int(X.loc[d, "nodes"]),
                      "edges": int(X.loc[d, "edges"]), "ands": int(X.loc[d, "and"]),
                      "depth": int(X.loc[d, "depth"]),
                      "fanout_max": int(round(np.expm1(X.loc[d, "fanout_max_log"]))),
                      "ninv": float(X.loc[d, "ninv_ratio"]),
                      "area": float(np.median(stats[d][STAT_IDX["area"]])),
                      "delay": float(np.median(stats[d][STAT_IDX["delay"]]))} for d in designs],
        "per_circuit": per_circuit,
        "demo": {"designs": test_designs, "pred": pred,
                 "recipes": ["".join(map(str, r)) for r in load_recipe_table().tolist()],
                 "actual": {t: [[round(float(v), 2) for v in stats[d][STAT_IDX[t]]] for d in test_designs]
                            for t in TARGETS}},
        "facts": {"fanout_std_z_raw": z("fanout_std"), "fanout_std_z_log": z("fanout_std_log"),
                  "cv_median": cv},
    }
    WEB_DIR.mkdir(exist_ok=True)
    (WEB_DIR / "data.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print("wrote", WEB_DIR / "data.json", (WEB_DIR / "data.json").stat().st_size, "bytes")
    print(out["facts"])
    print(pd.DataFrame(per_circuit).round(3).to_string())
    print(pd.DataFrame(out["circuits"]).to_string())


if __name__ == "__main__":
    main()
