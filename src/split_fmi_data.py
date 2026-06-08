"""
Split FMI data into individual station files for federated training
"""
import pandas as pd
from pathlib import Path
import sys

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
FMI_DATA = PROJECT_ROOT / "data" / "raw" / "fmi_data_30.csv"
STATION_DIR = Path(__file__).parent / "fmi_preprocessed" / "federated_stations"

print("="*70)
print("FMI DATA SPLITTING FOR FEDERATED LEARNING")
print("="*70)

# Create output directory
STATION_DIR.mkdir(parents=True, exist_ok=True)
print(f"\nOutput directory: {STATION_DIR}")

# Load data
print(f"\nLoading FMI data from: {FMI_DATA}")
if not FMI_DATA.exists():
    print(f"[ERROR] File not found: {FMI_DATA}")
    sys.exit(1)

df = pd.read_csv(FMI_DATA)
print(f"Loaded {len(df)} rows, {len(df.columns)} columns")
print(f"Columns: {list(df.columns)}")

# Check for station_id column (may be named differently)
station_col = None
for col in df.columns:
    if 'station' in col.lower():
        station_col = col
        break

if station_col is None:
    print(f"\n[ERROR] No station column found!")
    print(f"Available columns: {list(df.columns)}")
    sys.exit(1)

print(f"Using station column: '{station_col}'")

# Get unique stations (sorted)
stations = sorted(df[station_col].unique())
print(f"\nFound {len(stations)} unique stations: {stations}")

# Limit to 21 stations as per project spec
stations = stations[:21]
print(f"Using first 21 stations: {stations}")

# Split into individual files
print(f"\nSplitting data into station files...")
for idx, station_id in enumerate(stations, 1):
    station_data = df[df[station_col] == station_id].copy()
    
    # Save with numeric station index (station_0.csv, station_1.csv, etc)
    output_file = STATION_DIR / f"station_{idx-1}.csv"
    station_data.to_csv(output_file, index=False)
    
    print(f"  [{idx:2d}/21] station_{idx-1}.csv: {len(station_data)} rows")

print(f"\n[OK] Split complete!")
print(f"Created {len(stations)} station files in: {STATION_DIR}")
