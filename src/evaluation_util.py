"""
evaluation_utils.py
-------------------
Cross-method comparison helpers and pretty printers.

These functions complement ``Evaluation.FederatedTrainer.evaluate(...)``,
which already produces per-station and aggregate metrics for a SINGLE
method. The utilities here:

    * compare_systems            -- one-row-per-method comparison DataFrame
    * compute_station_statistics -- per-station stats across methods
    * print_evaluation_summary   -- formatted single-method report
    * print_comparison           -- formatted multi-method report
    * print_convergence_summary  -- training-loop summary
    * save_predictions           -- dump predictions to CSV
    * save_station_metrics       -- dump per-station metrics to CSV
"""

from __future__ import annotations

from typing import Any, Dict, Iterable

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------
# Comparison tables
# ----------------------------------------------------------------------
def compare_systems(
    results_by_method: Dict[str, Dict[str, Any]],
    split: str = "test",
) -> pd.DataFrame:
    """
    Build a one-row-per-method comparison table from a dict of evaluations.

    Parameters
    ----------
    results_by_method
        ``{method_name: trainer.evaluate(...)}``. Each value must follow
        the dict shape produced by ``FederatedTrainer.evaluate``:
            { "station_metrics": {sid: {mse, mae, rmse, r2, ...}},
              "aggregate":       {"mse", "mae", "rmse", "r2"} }.
    split
        Kept for API symmetry with sibling helpers; not used here because
        the evaluations are already split-specific.

    Returns
    -------
    pd.DataFrame with columns
        System | MSE | MAE | RMSE | R2 | Std RMSE | Min RMSE | Max RMSE
    """
    rows = []
    for method_name, eval_res in results_by_method.items():
        agg = eval_res["aggregate"]
        station_rmses = [
            m["rmse"] for m in eval_res["station_metrics"].values()
        ]
        rows.append({
            "System":   method_name,
            "MSE":      float(agg["mse"]),
            "MAE":      float(agg["mae"]),
            "RMSE":     float(agg["rmse"]),
            "R2":       float(agg["r2"]),
            "Std RMSE": float(np.std(station_rmses)) if station_rmses else 0.0,
            "Min RMSE": float(np.min(station_rmses)) if station_rmses else 0.0,
            "Max RMSE": float(np.max(station_rmses)) if station_rmses else 0.0,
        })
    return pd.DataFrame(rows)


def compute_station_statistics(
    results_by_method: Dict[str, Dict[str, Any]],
) -> pd.DataFrame:
    """
    Long-form per-station table:  method | station_id | mse | mae | rmse | r2.
    Useful for grouped plots / pairwise tests.
    """
    rows = []
    for method_name, eval_res in results_by_method.items():
        for sid, m in eval_res["station_metrics"].items():
            rows.append({
                "method":     method_name,
                "station_id": int(sid),
                "mse":        float(m["mse"]),
                "mae":        float(m["mae"]),
                "rmse":       float(m["rmse"]),
                "r2":         float(m["r2"]),
            })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Pretty printers
# ----------------------------------------------------------------------
def print_evaluation_summary(method_name: str,
                             eval_res: Dict[str, Any]) -> None:
    """
    Print aggregate + per-station metrics for one method.
    """
    agg = eval_res["aggregate"]
    print(f"\n  Evaluation: {method_name}")
    print("  " + "-" * 60)
    print(f"    Aggregate -> "
          f"MSE={agg['mse']:.4f}  MAE={agg['mae']:.4f}  "
          f"RMSE={agg['rmse']:.4f}  R2={agg['r2']:.4f}")
    print(f"    Per station (RMSE):")
    rows: Iterable[tuple] = sorted(eval_res["station_metrics"].items())
    for sid, m in rows:
        print(f"      Station {sid}: RMSE={m['rmse']:.4f}  "
              f"MAE={m['mae']:.4f}  R2={m['r2']:.4f}")


def print_comparison(comparison_df: pd.DataFrame) -> None:
    """Print the comparison DataFrame with fixed-width formatting."""
    print("\n  Cross-method comparison")
    print("  " + "-" * 70)
    fmt = comparison_df.copy()
    for c in ("MSE", "MAE", "RMSE", "R2", "Std RMSE", "Min RMSE", "Max RMSE"):
        if c in fmt.columns:
            fmt[c] = fmt[c].map(lambda x: f"{x:.4f}")
    print(fmt.to_string(index=False))


def print_convergence_summary(train_res: Dict[str, Any]) -> None:
    """Print convergence + final-loss diagnostics of a federated training run."""
    print(f"    Converged: {train_res.get('converged', False)}")
    print(f"    Iterations: {train_res.get('num_iterations', 'n/a')}")
    if train_res.get("convergence_history"):
        hist = train_res["convergence_history"]
        print(f"    Final max parameter change: {hist[-1]:.6f}")
    if train_res.get("train_losses"):
        print(f"    Final train loss: {train_res['train_losses'][-1]:.4f}")
    if train_res.get("val_losses"):
        print(f"    Final val   loss: {train_res['val_losses'][-1]:.4f}")


# ----------------------------------------------------------------------
# CSV dumps
# ----------------------------------------------------------------------
def save_predictions(eval_res: Dict[str, Any], output_path: str) -> None:
    """
    Dump (station_id, y_true, y_pred) for every evaluated sample.
    """
    rows = []
    for sid, m in eval_res["station_metrics"].items():
        y_true = np.asarray(m["targets"]).ravel()
        y_pred = np.asarray(m["predictions"]).ravel()
        for yt, yp in zip(y_true, y_pred):
            rows.append({
                "station_id": int(sid),
                "y_true":     float(yt),
                "y_pred":     float(yp),
            })
    pd.DataFrame(rows).to_csv(output_path, index=False)


def save_station_metrics(eval_res: Dict[str, Any], output_path: str) -> None:
    """
    Dump per-station MSE / MAE / RMSE / R2 to a CSV.
    """
    rows = []
    for sid, m in sorted(eval_res["station_metrics"].items()):
        rows.append({
            "station_id": int(sid),
            "mse":  float(m["mse"]),
            "mae":  float(m["mae"]),
            "rmse": float(m["rmse"]),
            "r2":   float(m["r2"]),
        })
    pd.DataFrame(rows).to_csv(output_path, index=False)