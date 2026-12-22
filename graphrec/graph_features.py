"""Compute graph-theoretic features for each design's initial AIG.

AIG conventions (see dataset_tools/prepare_data.py and CREDITS.md):
  * edge_index[:, i] = (receiving gate v, signal source u)  -> edge points v -> u
  * edge_type[i] = 1 if that fan-in edge is inverted
  * node_type: 0 = primary input (PI), 1 = primary output (PO), 2 = AND gate
    (checked at runtime by `check_node_types`)

In "signal direction" a wire goes u -> v (source to receiving gate). All
depth / level computations below use signal direction.

Features are grouped so ablations can switch whole groups on and off:
  SIZE        - vertex / edge counts only (no structure)
  UNDIRECTED  - SIZE + undirected degree statistics + triangle motif
  DIRECTED    - UNDIRECTED + longest path / levels / fan-in vs fan-out / diamond motif
  FULL        - DIRECTED + inverted-edge (NOT) statistics

Run:  python -m graphrec.graph_features      (writes outputs/features.csv)
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from dataset_tools.prepare_data import load_design_graphs

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "outputs"
FEATURES_CSV = OUT_DIR / "features.csv"

PI, PO, AND = 0, 1, 2

SIZE = ["log_nodes", "log_edges", "log_pi", "log_po", "log_and"]
UNDIRECTED = SIZE + ["udeg_mean", "udeg_std", "udeg_max_log", "udeg_gini",
                     "udeg_frac_ge4", "triangle_frac"]
DIRECTED = UNDIRECTED + ["log_depth", "depth_over_logn", "width_max_frac",
                         "level_mean_frac", "po_depth_balance", "fanout_mean",
                         "fanout_std", "fanout_max_log", "fanout_gini",
                         "fanout_frac_ge2", "dangling_frac", "diamond_frac"]
FULL = DIRECTED + ["inv_edge_ratio", "ninv0_frac", "ninv1_frac", "ninv2_frac",
                   "po_inv_ratio"]
FEATURE_GROUPS: Dict[str, list] = {
    "size": SIZE, "undirected": UNDIRECTED, "directed": DIRECTED, "full": FULL,
}


def gini(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=np.float64))
    if x.size == 0 or x.sum() == 0:
        return 0.0
    n = x.size
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def check_node_types(node_type: np.ndarray, ninv: np.ndarray, fanin: np.ndarray) -> None:
    """Sanity-check the PI/PO/AND coding by fan-in counts."""
    for t, expected in ((PI, 0), (AND, 2)):
        sel = node_type == t
        if sel.any() and not np.all(fanin[sel] == expected):
            raise ValueError(f"node_type {t} does not have fan-in {expected}; check coding")
    if (node_type == PO).any() and not np.all(fanin[node_type == PO] == 1):
        raise ValueError("PO nodes should have exactly one fan-in")


def topo_levels(n: int, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Longest-path level of every node (Kahn's algorithm, layer by layer).

    Edges go src -> dst in signal direction. level = length of the longest path
    from any source (PI / constant) to the node. Raises if the graph has a cycle.
    """
    indeg = np.bincount(dst, minlength=n)
    order = np.argsort(src, kind="stable")
    dst_sorted = dst[order]
    ptr = np.concatenate([[0], np.cumsum(np.bincount(src, minlength=n))])
    level = np.full(n, -1, dtype=np.int64)
    frontier = np.flatnonzero(indeg == 0)
    lvl, seen = 0, 0
    while frontier.size:
        level[frontier] = lvl
        seen += frontier.size
        starts, ends = ptr[frontier], ptr[frontier + 1]
        lens = ends - starts
        if lens.sum() == 0:
            break
        # concatenate ranges [starts[i], ends[i]) without a Python loop
        idx = np.repeat(starts - np.concatenate([[0], np.cumsum(lens)[:-1]]), lens) + np.arange(lens.sum())
        targets = dst_sorted[idx]
        dec = np.bincount(targets, minlength=n)
        touched = np.flatnonzero(dec)
        indeg[touched] -= dec[touched]
        frontier = touched[indeg[touched] == 0]
        lvl += 1
    if seen != n:
        raise ValueError(f"graph has a cycle or unreachable nodes ({seen}/{n} levelled)")
    return level


def design_features(g: Dict) -> Dict[str, float]:
    node_type = g["node_type"].numpy()
    ninv = g["ninv"].numpy()
    recv, srcn = g["edge_index"].numpy()          # recv <- srcn  (official direction)
    etype = g["edge_type"].numpy()
    n, m = node_type.size, recv.size

    fanin = np.bincount(recv, minlength=n)
    fanout = np.bincount(srcn, minlength=n)
    check_node_types(node_type, ninv, fanin)
    is_and, is_po, is_pi = node_type == AND, node_type == PO, node_type == PI
    n_and, n_po, n_pi = int(is_and.sum()), int(is_po.sum()), int(is_pi.sum())

    f = {
        "nodes": n, "edges": m, "pi": n_pi, "po": n_po, "and": n_and,
        "log_nodes": math.log(n), "log_edges": math.log(m), "log_pi": math.log1p(n_pi),
        "log_po": math.log1p(n_po), "log_and": math.log1p(n_and),
    }

    # --- undirected view: total degree, triangles among (gate, fanin, fanin) ---
    udeg = fanin + fanout
    f.update(udeg_mean=udeg.mean(), udeg_std=udeg.std(), udeg_max_log=math.log1p(udeg.max()),
             udeg_gini=gini(udeg), udeg_frac_ge4=float((udeg >= 4).mean()))

    # padded fan-in table fi[v] = (a, b), -1 if missing
    order = np.argsort(recv, kind="stable")
    fi = np.full((n, 2), -1, dtype=np.int64)
    r_sorted, s_sorted = recv[order], srcn[order]
    first = np.concatenate([[True], r_sorted[1:] != r_sorted[:-1]])
    slot = np.where(first, 0, 1)
    fi[r_sorted, slot] = s_sorted
    and_ids = np.flatnonzero(is_and)
    a, b = fi[and_ids, 0], fi[and_ids, 1]
    fa, fb = fi[a], fi[b]
    # triangle: one fan-in of v is itself a fan-in of the other (undirected 3-cycle)
    tri = (fb == a[:, None]).any(1) | (fa == b[:, None]).any(1)
    # diamond (reconvergence): both fan-ins share a common fan-in (directed 2-hop)
    dia = ((fa[:, :, None] == fb[:, None, :]) & (fa[:, :, None] >= 0)).any((1, 2))
    f["triangle_frac"] = float(tri.mean()) if and_ids.size else 0.0
    f["diamond_frac"] = float(dia.mean()) if and_ids.size else 0.0

    # --- directed view: longest path / levels (signal direction srcn -> recv) ---
    level = topo_levels(n, srcn, recv)
    depth = int(level.max())
    width = np.bincount(level)
    po_lv = level[is_po] if n_po else np.array([depth])
    f.update(log_depth=math.log1p(depth), depth_over_logn=depth / math.log(n),
             width_max_frac=width.max() / n, level_mean_frac=level.mean() / max(depth, 1),
             po_depth_balance=po_lv.mean() / max(depth, 1))
    drivers = ~is_po                                   # nodes that can drive wires
    fo = fanout[drivers]
    f.update(fanout_mean=fo.mean(), fanout_std=fo.std(), fanout_max_log=math.log1p(fo.max()),
             fanout_gini=gini(fo), fanout_frac_ge2=float((fo >= 2).mean()),
             dangling_frac=float((fanout[is_and] == 0).mean()) if n_and else 0.0)

    # --- inversion (NOT edges) ---
    f["inv_edge_ratio"] = float(etype.mean())
    na = ninv[is_and]
    for k in (0, 1, 2):
        f[f"ninv{k}_frac"] = float((na == k).mean()) if n_and else 0.0
    f["po_inv_ratio"] = float(ninv[is_po].mean()) if n_po else 0.0
    f["depth"] = depth

    # --- features named in the research questions (RQ1-RQ3) ---
    f["internal_ratio"] = n_and / n                       # internal (AND) vertices / all vertices
    gate_lv = level[is_and] if n_and else np.array([0])   # depth distribution of internal vertices
    f["depth_p50_log"] = math.log1p(np.percentile(gate_lv, 50))
    f["depth_p95_log"] = math.log1p(np.percentile(gate_lv, 95))
    f["ninv_ratio"] = float(na.sum() / (2 * n_and)) if n_and else 0.0  # inverted share of AND inputs
    return f


def compute_all(force: bool = False) -> pd.DataFrame:
    if FEATURES_CSV.exists() and not force:
        return pd.read_csv(FEATURES_CSV, index_col="design")
    graphs = load_design_graphs()
    rows = {}
    for design in sorted(graphs):
        rows[design] = design_features(graphs[design])
        print(f"[features] {design:<14s} nodes={rows[design]['nodes']:>8d} depth={rows[design]['depth']:>5d}")
    df = pd.DataFrame.from_dict(rows, orient="index")
    df.index.name = "design"
    OUT_DIR.mkdir(exist_ok=True)
    df.to_csv(FEATURES_CSV)
    return df


if __name__ == "__main__":
    compute_all(force=True)
    print(f"wrote {FEATURES_CSV}")
