"""
load_fmi_csv.py
---------------
Bridge between the preprocessed FMI CSV files and the in-memory
``station_data + graph + edge_weights`` dict format expected by
``FederatedTrainer``.

What it does
------------
1. Reads ``fmi_preprocessed/train_data.csv``, ``val_data.csv``,
   ``test_data.csv`` (already chronologically split during preprocessing).
2. Reads ``stations.csv`` and keeps only the stations that appear in
   the training data.
3. Builds, per station, an ``(X, y)`` regression dataset:
       y = wind_dir_sin   (target; sin of the wind direction)
       X = [wind_speed_normalized, temperature_normalized,
            humidity_normalized,  air_pressure_normalized,
            hour_sin, hour_cos, month_sin, month_cos,
            wind_dir_cos]                                   (9 features)
   The choice of label and features follows the columns already produced
   by the preprocessing step. ``wind_dir_cos`` is included as a feature
   because the (sin, cos) pair together encode the angle on the circle.
4. Builds the federated graph from station (lat, lon) coordinates,
   with three options:
       - "fully_connected" : every pair connected, weight = 1/dist
       - "knn"             : k nearest neighbours, weight = 1
       - "gaussian"        : k nearest neighbours,
                             weight = exp(-d^2 / (2 sigma^2)),
                             sigma = median pairwise distance.

The returned dict shape matches what ``FederatedTrainer`` and
``generate_data.generate_synthetic_weather_data`` already produce.
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


# Features and target hard-coded to the columns produced by
# preprocess_fmi_data.py. Adjust here if your preprocessing changes.
FEATURE_COLUMNS: List[str] = [
    "wind_speed_normalized",
    "temperature_normalized",
    "humidity_normalized",
    "air_pressure_normalized",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "wind_dir_cos",     # the OTHER circular component as a feature
]
TARGET_COLUMN: str = "wind_dir_sin"


# ----------------------------------------------------------------------
# Internal helpers
# ----------------------------------------------------------------------
def _haversine_km(lat1: float, lon1: float,
                  lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres."""
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = (np.sin(dphi / 2.0) ** 2 +
         np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2)
    return float(2.0 * R * np.arcsin(np.sqrt(a)))


def _pairwise_distance_matrix(
    coords: Dict[int, Tuple[float, float]],
    sids: List[int],
) -> np.ndarray:
    n = len(sids)
    D = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            lat_i, lon_i = coords[sids[i]]
            lat_j, lon_j = coords[sids[j]]
            D[i, j] = D[j, i] = _haversine_km(lat_i, lon_i, lat_j, lon_j)
    return D


def _build_graph(
    coords: Dict[int, Tuple[float, float]],
    method: str = "gaussian",
    k: int = 3,
) -> Tuple[Dict[int, List[int]], Dict[Tuple[int, int], float]]:
    """
    Build the federated graph from station coordinates.

    Returns
    -------
    (graph, edge_weights)
        graph[i]                  -> list of neighbour station IDs
        edge_weights[(min, max)]  -> symmetric edge weight A_ij
    """
    sids = sorted(coords.keys())
    n = len(sids)
    if n < 2:
        return {s: [] for s in sids}, {}

    D = _pairwise_distance_matrix(coords, sids)

    graph: Dict[int, List[int]] = {s: [] for s in sids}
    edge_weights: Dict[Tuple[int, int], float] = {}

    if method == "fully_connected":
        for i in range(n):
            for j in range(i + 1, n):
                dist = max(D[i, j], 1e-6)
                a_ij = 1.0 / dist
                graph[sids[i]].append(sids[j])
                graph[sids[j]].append(sids[i])
                edge_weights[tuple(sorted([sids[i], sids[j]]))] = a_ij

    elif method in ("knn", "gaussian"):
        # symmetric kNN: include {i,j} if j in kNN(i) OR i in kNN(j)
        k_eff = min(k, n - 1)
        knn = []
        for i in range(n):
            order = np.argsort(D[i])
            knn.append(set(j for j in order if j != i)
                       .intersection(set(order[1:k_eff + 1].tolist())))
        sigma = float(np.median(D[np.triu_indices(n, k=1)])) or 1.0
        for i in range(n):
            for j in range(i + 1, n):
                if (j in knn[i]) or (i in knn[j]):
                    if method == "knn":
                        a_ij = 1.0
                    else:
                        a_ij = float(np.exp(-D[i, j] ** 2 /
                                            (2.0 * sigma ** 2)))
                    graph[sids[i]].append(sids[j])
                    graph[sids[j]].append(sids[i])
                    edge_weights[tuple(sorted([sids[i], sids[j]]))] = a_ij
    else:
        raise ValueError(f"Unknown graph method: {method!r}")

    # Normalise outgoing weights so each node's neighbour-sum is 1.
    # This stabilises the comparison across alpha sweeps.
    for s in sids:
        neigh = graph[s]
        if not neigh:
            continue
        total = sum(edge_weights[tuple(sorted([s, nb]))] for nb in neigh)
        if total > 0:
            for nb in neigh:
                key = tuple(sorted([s, nb]))
                edge_weights[key] /= total

    return graph, edge_weights


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------
def load_federation_from_csv(
    data_dir: str = "fmi_preprocessed",
    stations_csv: str = "stations.csv",
    graph_method: str = "gaussian",
    k: int = 3,
    feature_columns: List[str] = None,
    target_column: str = None,
) -> Tuple[
    Dict[int, Dict[str, np.ndarray]],
    Dict[int, List[int]],
    Dict[Tuple[int, int], float],
    Dict[int, Tuple[float, float]],
]:
    """
    Load the preprocessed CSVs and build the federation dicts.

    Parameters
    ----------
    data_dir
        Folder containing train_data.csv, val_data.csv, test_data.csv.
    stations_csv
        Station metadata file with columns
        ``station_id, station, lat, lon``.
    graph_method, k
        Passed to ``_build_graph``.
    feature_columns, target_column
        Override the default feature / target columns.

    Returns
    -------
    station_data, graph, edge_weights, coords
        station_data[sid] = {"X_train", "y_train",
                             "X_val",   "y_val",
                             "X_test",  "y_test"}
    """
    feats = feature_columns or FEATURE_COLUMNS
    target = target_column or TARGET_COLUMN

    splits: Dict[str, pd.DataFrame] = {}
    for name in ("train", "val", "test"):
        path = os.path.join(data_dir, f"{name}_data.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing split file: {path}")
        splits[name] = pd.read_csv(path)

    # Stations present in the training data
    sids_in_data = sorted(splits["train"]["station_id"].unique().tolist())

    # Sanity-check feature columns exist
    missing = [c for c in feats + [target]
               if c not in splits["train"].columns]
    if missing:
        raise ValueError(
            f"Columns missing from train_data.csv: {missing}. "
            f"Available: {sorted(splits['train'].columns.tolist())}"
        )

    # Load station metadata, keep only stations that appear in the data
    meta_path = stations_csv
    if not os.path.exists(meta_path):
        # Try ../stations.csv as a fallback
        alt = os.path.join(os.path.dirname(data_dir) or ".", "stations.csv")
        if os.path.exists(alt):
            meta_path = alt
        else:
            raise FileNotFoundError(f"Missing stations metadata: {stations_csv}")
    meta = pd.read_csv(meta_path)
    meta = meta[meta["station_id"].isin(sids_in_data)].copy()
    if len(meta) != len(sids_in_data):
        missing_meta = sorted(set(sids_in_data) - set(meta["station_id"]))
        raise ValueError(
            f"Missing metadata for stations: {missing_meta}"
        )

    coords: Dict[int, Tuple[float, float]] = {
        int(r.station_id): (float(r.lat), float(r.lon))
        for r in meta.itertuples(index=False)
    }

    # Build per-station arrays
    station_data: Dict[int, Dict[str, np.ndarray]] = {}
    for sid in sids_in_data:
        per_split: Dict[str, np.ndarray] = {}
        for name, df in splits.items():
            sub = df[df["station_id"] == sid].dropna(
                subset=feats + [target]
            )
            if len(sub) == 0 and name == "train":
                raise ValueError(
                    f"Station {sid} has zero training rows after dropna"
                )
            X = sub[feats].to_numpy(dtype=float)
            y = sub[target].to_numpy(dtype=float)
            per_split[f"X_{name}"] = X
            per_split[f"y_{name}"] = y
        station_data[int(sid)] = per_split

    graph, edge_weights = _build_graph(coords, method=graph_method, k=k)
    return station_data, graph, edge_weights, coords