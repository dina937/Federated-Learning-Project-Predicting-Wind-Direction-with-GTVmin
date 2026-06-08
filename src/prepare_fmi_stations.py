"""
Prepare FMI data by splitting into 21 station files with good data quality
"""
import pandas as pd
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent
FMI_DATA = PROJECT_ROOT / "data" / "raw" / "fmi_data_30.csv"
STATION_DIR = Path(__file__).parent / "fmi_preprocessed" / "federated_stations"

print("="*70)
print("FMI DATA PREPARATION FOR FEDERATED LEARNING")
print("="*70)

# Clean and recreate output directory
STATION_DIR.mkdir(parents=True, exist_ok=True)
for f in STATION_DIR.glob("*.csv"):
    f.unlink()

# Load data
print(f"\nLoading FMI data from: {FMI_DATA}")
if not FMI_DATA.exists():
    print(f"[ERROR] File not found: {FMI_DATA}")
    exit(1)

df = pd.read_csv(FMI_DATA)
print(f"Loaded {len(df)} rows")

# Find station column
station_col = None
for col in df.columns:
    if 'station' in col.lower():
        station_col = col
        break
        
print(f"Station column: '{station_col}'")

# Get all unique stations
all_stations = sorted(df[station_col].unique())
print(f"\nTotal unique stations: {len(all_stations)}")

# Check data quality for each station
print(f"\nChecking data quality...\n")
valid_stations = []

for station_id in all_stations:
    station_data = df[df[station_col] == station_id].copy()
    
    # Drop rows with any NaN
    station_data_clean = station_data.dropna()
    
    # Only keep if has sufficient data
    if len(station_data_clean) >= 5000:
        valid_stations.append((station_id, len(station_data_clean)))
        print(f"  {station_id}: {len(station_data_clean):5d} rows - [OK]")
    else:
        print(f"  {station_id}: {len(station_data_clean):5d} rows - [SKIP] (insufficient data)")

print(f"\nValid stations: {len(valid_stations)}")

# Select first 21 valid stations
selected_stations = [s[0] for s in valid_stations[:21]]
print(f"Selected 21 stations: {selected_stations}\n")

# Create individual station files
print("Creating station files...\n")
for idx, station_id in enumerate(selected_stations):
    station_data = df[df[station_col] == station_id].copy()
    
    # Drop NaN values
    station_data = station_data.dropna()
    
    # Save
    output_file = STATION_DIR / f"station_{idx}.csv"
    station_data.to_csv(output_file, index=False)
    
    print(f"  station_{idx}.csv: {len(station_data)} rows (from station {station_id})")

print(f"\n[OK] Prepared 21 station files successfully!")
