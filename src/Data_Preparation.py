"""
Phase 1 — Data Preparation for FMI weather-station data
=======================================================

Goal
----
Load, clean, and structure FMI data on a per-station basis so that
downstream models (baseline / k-NN / fully-connected) all train on a
consistent, leak-free feature set.

Key design choices
-------------------
1. Wind direction is CIRCULAR (0 deg == 360 deg). We immediately convert it
   to (sin, cos) components and treat THOSE as canonical. We never average or
   interpolate raw degrees, because the mean of 359 deg and 1 deg is 180 deg --
   the exact opposite direction. Missing directions are filled in sin/cos space.

2. NO LEAKAGE. Each station is sorted by time. Lag features and rolling means
   only look backwards. The StandardScaler is fit on TRAIN rows only and then
   applied to validation/test rows.

3. PER-STATION processing. Stations are cleaned, feature-engineered, and scaled
   independently (their own scaler), matching the per-station evaluation setup.

Usage
-----
    df = load_data("fmi_data.csv")
    stations = prepare_all_stations(df)
    # stations["Helsinki"] -> dict with train/val/test arrays + scaler + feature names
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Raw continuous measurements we expect from FMI. Adjust to match your CSV.
# (Names follow common FMI / SmartMet conventions; rename as needed.)
BASE_MEASUREMENTS = [
    "temperature",    # air temperature, deg C
    "humidity",       # relative humidity, %
    "air_pressure",   # air pressure, hPa
    "wind_speed",     # wind speed, m/s
    "precipitation",  # precipitation amount, mm
]

wind_direction = "wind_direction"   # raw wind direction in DEGREES (0-360)
timestamp = "timestamp"             # timestamp column
station_id = "station_id"         # grouping key

# Lag and rolling-window settings (in number of hourly steps).
LAGS = [1, 2, 3, 24]               # previous hours + same hour yesterday
ROLLING_WINDOWS = [3, 24]          # short-term and daily rolling averages

# Chronological split fractions (train, val, test). Must sum to <= 1.0.
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_data(csv_path: str) -> pd.DataFrame:
    """Load the FMI CSV and do minimal, station-agnostic cleanup."""
    df = pd.read_csv(csv_path)

    # Parse time and enforce a clean, sorted, deduplicated index per station.
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors="coerce")
    df = df.dropna(subset=['timestamp', 'station_id'])
    df = df.sort_values(['station_id', 'timestamp']).reset_index(drop=True)

    # Drop exact duplicate (station, time) rows, keeping the first occurrence.
    df = df.drop_duplicates(subset=['station_id', 'timestamp'], keep="first")
    return df


# ---------------------------------------------------------------------------
# Circular wind direction handling
# ---------------------------------------------------------------------------

def add_wind_dir_components(df: pd.DataFrame) -> pd.DataFrame:
    """Convert raw wind direction (degrees) into sin/cos components.

    359 deg and 1 deg map to nearly identical (sin, cos) points, so the model
    sees them as close -- which is the whole point of this representation.
    The target `wind_dir_sin` lives here too.
    """
    df = df.copy()
    radians = np.deg2rad(df[wind_direction].astype(float))
    df["wind_dir_sin"] = np.sin(radians)
    df["wind_dir_cos"] = np.cos(radians)
    return df


def fill_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values WITHIN a single station, time-ordered.

    - Linear continuous channels: time-based interpolation, then ffill/bfill
      for any edge gaps.
    - Wind direction: interpolate in (sin, cos) space ONLY, never in degrees.
      We then renormalize so (sin, cos) stays on the unit circle.
    """
    df = df.copy().sort_values(['timestamp'])

    # Continuous measurements: limit interpolation so we don't invent long runs.
    for col in BASE_MEASUREMENTS:
        if col in df.columns:
            df[col] = (
                df[col]
                .interpolate(method="linear", limit=6, limit_direction="both")
                .ffill()
                .bfill()
            )

    # Circular fill: interpolate the two components, then project back to the
    # unit circle so the direction stays valid.
    for comp in ["wind_dir_sin", "wind_dir_cos"]:
        df[comp] = (
            df[comp]
            .interpolate(method="linear", limit=6, limit_direction="both")
            .ffill()
            .bfill()
        )
    norm = np.sqrt(df["wind_dir_sin"] ** 2 + df["wind_dir_cos"] ** 2)
    norm = norm.replace(0.0, np.nan)  # avoid divide-by-zero on all-missing edge
    df["wind_dir_sin"] = df["wind_dir_sin"] / norm
    df["wind_dir_cos"] = df["wind_dir_cos"] / norm
    df[["wind_dir_sin", "wind_dir_cos"]] = (
        df[["wind_dir_sin", "wind_dir_cos"]].ffill().bfill()
    )

    return df


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cyclical encodings for hour-of-day and day-of-year (also circular!)."""
    df = df.copy()
    hour = df[timestamp].dt.hour
    doy = df[timestamp].dt.dayofyear

    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return df


def add_lag_and_rolling(df: pd.DataFrame) -> pd.DataFrame:
    """Add backward-only lag features and rolling averages.

    Operates on continuous measurements plus the wind components. All shifts
    are positive (look into the past), so no future information leaks in.
    Rolling means use `closed='left'` so the current row is excluded.
    """
    df = df.copy().sort_values(timestamp)
    feature_cols = [c for c in BASE_MEASUREMENTS if c in df.columns]
    feature_cols += ["wind_dir_sin", "wind_dir_cos"]

    for col in feature_cols:
        for lag in LAGS:
            df[f"{col}_lag{lag}"] = df[col].shift(lag)
        for win in ROLLING_WINDOWS:
            # min_periods=win keeps early, partially-filled windows out.
            df[f"{col}_roll{win}"] = (
                df[col].shift(1).rolling(window=win, min_periods=win).mean()
            )

    return df


def engineer_station(df_station: pd.DataFrame) -> pd.DataFrame:
    """Full feature pipeline for ONE station's time-ordered frame."""
    df = add_wind_dir_components(df_station)
    df = fill_missing(df)
    df = add_time_features(df)
    df = add_lag_and_rolling(df)

    # Drop the warm-up rows where the longest lag/rolling window is undefined.
    max_lookback = max(max(LAGS), max(ROLLING_WINDOWS))
    df = df.iloc[max_lookback:].reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Splitting + scaling (per station, leak-free)
# ---------------------------------------------------------------------------

@dataclass
class StationData:
    """Container for one station's prepared, scaled data."""
    station_id: str
    feature_names: list[str]
    target_name: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    scaler: StandardScaler
    times: dict[str, pd.Series] = field(default_factory=dict)


def chronological_split(n: int, fractions=SPLIT_FRACTIONS):
    """Return integer index boundaries for a time-ordered split."""
    train_frac, val_frac, _ = fractions
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    return train_end, val_end


def prepare_station(
    df_station: pd.DataFrame,
    station_id: str,
    target: str = "wind_dir_sin",
) -> StationData | None:
    """Engineer, split chronologically, and scale a single station.

    Returns None if the station has too little usable data after warm-up.
    """
    df = engineer_station(df_station)

    # Feature set = everything engineered, minus identifiers, time, and targets.
    exclude = {station_id, timestamp, "wind_dir_sin", "wind_dir_cos", 'wind_direction'}
    feature_names = [c for c in df.columns if c not in exclude]

    # Any residual NaNs (from edge gaps) make a row unusable -- drop them.
    needed = feature_names + [target]
    df = df.dropna(subset=needed).reset_index(drop=True)

    n = len(df)
    if n < 100:  # not enough to form a meaningful train/val/test split
        return None

    train_end, val_end = chronological_split(n)

    X = df[feature_names].to_numpy(dtype=float)
    y = df[target].to_numpy(dtype=float)

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    # Fit scaler on TRAIN ONLY, then transform every split with it.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    return StationData(
        station_id=station_id,
        feature_names=feature_names,
        target_name=target,
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test,
        scaler=scaler,
        times={
            "train": df[timestamp].iloc[:train_end].reset_index(drop=True),
            "val": df[timestamp].iloc[train_end:val_end].reset_index(drop=True),
            "test": df[timestamp].iloc[val_end:].reset_index(drop=True),
        },
    )


def prepare_all_stations(
    df: pd.DataFrame,
    target: str = "wind_dir_sin",
) -> dict[str, StationData]:
    """Run the full per-station pipeline over every station in the frame."""
    results: dict[str, StationData] = {}
    for station_id, group in df.groupby(['station_id'], sort=False):
        prepared = prepare_station(group, str(station_id), target=target)
        if prepared is not None:
            results[str(station_id)] = prepared
        else:
            print(f"[skip] station {station_id}: insufficient data after cleaning")
    return results


# ---------------------------------------------------------------------------
# Example entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    raw = load_data("fmi_data.csv")
    stations = prepare_all_stations(raw, target="wind_dir_sin")

    for sid, data in stations.items():
        print(
            f"{sid:>12} | features={len(data.feature_names):>3} | "
            f"train={data.X_train.shape[0]:>5} "
            f"val={data.X_val.shape[0]:>5} "
            f"test={data.X_test.shape[0]:>5}"
        )