"""
Clean individual station data files by handling NaN values
"""
import pandas as pd
from pathlib import Path
import numpy as np

STATION_DIR = Path(__file__).parent / "fmi_preprocessed" / "federated_stations"

print("="*70)
print("CLEANING STATION DATA (HANDLING NaN VALUES)")
print("="*70)

# List all station files
station_files = sorted(STATION_DIR.glob("station_*.csv"))
print(f"\nFound {len(station_files)} station files\n")

total_before = 0
total_after = 0
total_removed = 0

for idx, station_file in enumerate(station_files, 1):
    df = pd.read_csv(station_file)
    
    # Record stats before
    rows_before = len(df)
    nans_before = df.isnull().sum().sum()
    total_before += rows_before
    
    # Drop rows with any NaN values
    df_clean = df.dropna()
    rows_after = len(df_clean)
    rows_removed = rows_before - rows_after
    total_after += rows_after
    total_removed += rows_removed
    
    # Save cleaned data
    df_clean.to_csv(station_file, index=False)
    
    print(f"[{idx:2d}/21] {station_file.name}: {rows_before} -> {rows_after} rows (removed {rows_removed})")

print(f"\n{'='*70}")
print(f"SUMMARY")
print(f"{'='*70}")
print(f"Total rows before: {total_before}")
print(f"Total rows after:  {total_after}")
print(f"Total removed:     {total_removed} ({(total_removed/total_before)*100:.1f}%)")
print(f"\n[OK] Data cleaning complete!")
