"""
alpha_tuning.py
================
GTVMin alpha tuning for federated wind-direction prediction.

Produces a "Mean MSE (averaged over N stations)" summary table with
Train / Val / Test columns for three systems:

    Baseline (alpha = 0)   -- no graph, pure local ridge per station
    FL-A (K=3)             -- GTVMin over a k-NN graph, K=3
    FL-B (K=5)             -- GTVMin over a k-NN graph, K=5

Each FL system is tuned by sweeping alpha in {0, 0.01, 0.1} and keeping
the alpha that minimises the validation MSE.

Objective minimised by GTVMin (clean-alpha convention):

    sum_i  1/2 ( ||X_i w_i - y_i||^2 + lambda ||w_i||^2 )
         +  alpha/2 * sum_{i,j} A_ij ||w_i - w_j||^2

  - lambda  : LOCAL ridge penalty.  FIXED, the same for every system and
              every alpha. This is what keeps the baseline independent of alpha.
  - alpha   : graph-coupling strength. Only this is swept.

Stationary point per node (Jacobi fixed-point iteration):

    (X_i^T X_i + lambda I + alpha * deg_i * I) w_i
        = X_i^T y_i + alpha * sum_j A_ij w_j

At alpha = 0 this reduces to local ridge:  (X_i^T X_i + lambda I) w_i = X_i^T y_i
so the baseline cannot depend on alpha.
"""

import os
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

# ============================ CONFIG ============================
# >>> point these at your three split files <<<
TRAIN_FILE  = r"D:\path\to\train_data.csv"
VAL_FILE    = r"D:\path\to\val_data.csv"
TEST_FILE   = r"D:\path\to\test_data.csv"

STATION_COL = "station_id"
TARGET_COL  = "wind_dir_sin"     # circular target component already in the files

# model inputs: already-normalized weather vars + cyclical time encodings.
# (raw columns, wind_direction, wind_dir_cos, station_id, timestamp are NOT used as inputs)
FEATURE_COLS = [
    "wind_speed_normalized", "temperature_normalized",
    "humidity_normalized", "air_pressure_normalized",
    "hour_sin", "hour_cos", "month_sin", "month_cos",
]

# graph source for the k-NN station graph:
#   "features" -> mean training feature vector (these files have no coordinates)
GRAPH_FROM   = "features"

# usually leave these as-is
ALPHAS       = [0.0, 0.01, 0.1]                      # the three alpha values you want
K_VALUES     = {"FL-A (K=3)": 3, "FL-B (K=5)": 5}
RIDGE_LAMBDA = 1e-3          # fixed local L2 penalty (NOT swept)
N_ITER       = 300           # max fixed-point iterations
TOL          = 1e-7          # convergence tolerance on weight change
METRIC       = "mse"         # "mse" (matches your table header) or "rmse"
ROUND        = 2
OUT_DIR      = "."           # where csv / latex outputs are written
ADD_INTERCEPT = True
# ================================================================

def load_stations():
    """Load the three pre-split files and group rows by station.

    The files are already chronologically split and feature-normalized, so no
    re-splitting and no re-scaling is done here.

    Returns
    -------
    nodes       : list of dicts {"name", "train": (X, y), "val": (...), "test": (...)}
    graph_input : (n_stations, n_features) per-station mean training feature vectors
    feats       : feature column names used
    """
    dfs = {}
    for split, path in [("train", TRAIN_FILE), ("val", VAL_FILE), ("test", TEST_FILE)]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"{split} file not found: {path!r}")
        dfs[split] = pd.read_csv(path)

    missing = [c for c in FEATURE_COLS + [TARGET_COL, STATION_COL]
               if c not in dfs["train"].columns]
    if missing:
        raise KeyError(f"Columns missing from train file: {missing}")

    stations = sorted(dfs["train"][STATION_COL].unique())

    def to_xy(sub):
        X = sub[FEATURE_COLS].to_numpy(dtype=float)
        if ADD_INTERCEPT:
            X = np.hstack([X, np.ones((X.shape[0], 1))])
        y = sub[TARGET_COL].to_numpy(dtype=float)
        return X, y

    nodes, sigs = [], []
    for s in stations:
        node = {"name": str(s)}
        ok = True
        for split in ("train", "val", "test"):
            sub = dfs[split][dfs[split][STATION_COL] == s]
            if len(sub) == 0:
                print(f"  warning: station {s} has no {split} rows -> skipped")
                ok = False
                break
            node[split] = to_xy(sub)
        if not ok:
            continue
        nodes.append(node)
        sigs.append(dfs["train"][dfs["train"][STATION_COL] == s][FEATURE_COLS]
                    .to_numpy(dtype=float).mean(axis=0))

    if not nodes:
        raise RuntimeError("No usable stations found (each needs train/val/test rows).")
    return nodes, np.asarray(sigs), list(FEATURE_COLS)


def knn_graph(signatures, k):
    """Symmetric, unweighted k-NN adjacency over station signature vectors."""
    n = len(signatures)
    k = min(k, n - 1)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(signatures)   # +1 because each point is its own NN
    _, idx = nn.kneighbors(signatures)
    A = np.zeros((n, n))
    for i in range(n):
        for j in idx[i][1:]:        # skip self (column 0)
            A[i, j] = 1.0
    return np.maximum(A, A.T)        # symmetrise


def solve_gtvmin(nodes, A, alpha, ridge_lambda=RIDGE_LAMBDA, n_iter=N_ITER, tol=TOL):
    """Solve GTVMin by Jacobi fixed-point iteration. Returns W of shape (n_stations, n_features)."""
    n = len(nodes)
    d = nodes[0]["train"][0].shape[1]
    I = np.eye(d)

    XtX = [X.T @ X for X, _ in (nd["train"] for nd in nodes)]
    Xty = [X.T @ y for X, y in (nd["train"] for nd in nodes)]
    deg = A.sum(axis=1)

    # warm start = local ridge (this is exactly the alpha=0 solution)
    W = np.empty((n, d))
    for i in range(n):
        W[i] = np.linalg.solve(XtX[i] + ridge_lambda * I, Xty[i])
    if alpha == 0.0:
        return W

    for _ in range(n_iter):
        W_new = np.empty_like(W)
        for i in range(n):
            neigh = A[i] @ W                              # sum_j A_ij w_j
            M = XtX[i] + ridge_lambda * I + alpha * deg[i] * I
            rhs = Xty[i] + alpha * neigh
            W_new[i] = np.linalg.solve(M, rhs)
        if np.max(np.abs(W_new - W)) < tol:
            return W_new
        W = W_new
    return W


def split_error(W, nodes, split):
    """Mean over stations of per-station MSE (or RMSE) on the given split."""
    per = []
    for i, nd in enumerate(nodes):
        X, y = nd[split]
        mse = np.mean((y - X @ W[i]) ** 2)
        per.append(np.sqrt(mse) if METRIC == "rmse" else mse)
    return float(np.mean(per))


def run():
    nodes, graph_input, feats = load_stations()
    n = len(nodes)
    print(f"Loaded {n} stations | {len(feats)} features: {feats}")
    print(f"Graph built from: {GRAPH_FROM} | metric: {METRIC.upper()} | "
          f"ridge lambda: {RIDGE_LAMBDA} | alphas: {ALPHAS}\n")

    sweep = []   # full alpha sweep (for inspection / the report appendix)

    # ---- Baseline: empty graph, alpha = 0 (alpha is irrelevant here by construction) ----
    Wb = solve_gtvmin(nodes, np.zeros((n, n)), alpha=0.0)
    summary = [{
        "System": "Baseline (alpha=0)", "Alpha": 0.0,
        "Train": split_error(Wb, nodes, "train"),
        "Val":   split_error(Wb, nodes, "val"),
        "Test":  split_error(Wb, nodes, "test"),
    }]

    # ---- FL systems: sweep alpha, keep the lowest-Val alpha ----
    for label, k in K_VALUES.items():
        A = knn_graph(graph_input, k)
        best = None
        for a in ALPHAS:
            W = solve_gtvmin(nodes, A, alpha=a)
            row = {"System": label, "Alpha": a,
                   "Train": split_error(W, nodes, "train"),
                   "Val":   split_error(W, nodes, "val"),
                   "Test":  split_error(W, nodes, "test")}
            sweep.append(row)
            if best is None or row["Val"] < best["Val"]:
                best = row
        summary.append(best)

    sweep_df = pd.DataFrame(sweep)
    summ_df = pd.DataFrame(summary)

    # ---- print in the professor's exact format ----
    disp = summ_df.copy()
    disp[["Train", "Val", "Test"]] = disp[["Train", "Val", "Test"]].round(ROUND)

    def label_row(r):
        if r["System"].startswith("Baseline"):
            return "Baseline (alpha=0)"
        return r["System"]                      # e.g. "FL-A (K=3)" -- no alpha suffix, like the prof's table
    disp["System"] = disp.apply(label_row, axis=1)
    disp = disp[["System", "Train", "Val", "Test"]]

    metric_name = "RMSE" if METRIC == "rmse" else "MSE"
    print(f"Mean {metric_name} (averaged over {n} stations):")
    print(disp.to_string(index=False))

    # report which alpha each FL system selected (validation-best), as a footnote
    chosen = [f'{r["System"]}: alpha={r["Alpha"]:g}'
              for r in summary if not r["System"].startswith("Baseline")]
    print("\nSelected alpha (min validation " + metric_name + "): " + " | ".join(chosen))

    # ---- save outputs ----
    sweep_df.round(4).to_csv(os.path.join(OUT_DIR, "alpha_tuning_full.csv"), index=False)
    disp.to_csv(os.path.join(OUT_DIR, "summary_mse.csv"), index=False)
    with open(os.path.join(OUT_DIR, "summary_mse.tex"), "w") as fh:
        fh.write(disp.to_latex(index=False, float_format=f"%.{ROUND}f",
                               caption=f"Mean {metric_name} averaged over {n} stations.",
                               label="tab:mse"))
    print(f"\nSaved: alpha_tuning_full.csv, summary_mse.csv, summary_mse.tex")
    return sweep_df, summ_df


if __name__ == "__main__":
    run()
