#!/usr/bin/env python3
"""
FMI Weather Dasta Collection Script
Collects data in clean tabular format with aligned timestamps
Run directly with: python fmi_collector_clean.py
"""

import sys
from datetime import datetime, timedelta
from pathlib import Path

try:
    import requests
    import pandas as pd
    import numpy as np
    from xml.etree import ElementTree as ET
except ImportError as e:
    print(f"Missing package: {e}")
    print("Install with: pip install requests pandas numpy")
    sys.exit(1)


# CONFIGURATION
START_DATE = "2024-05-01"
END_DATE = "2025-05-30"
OUTPUT_FILE = "fmi_weather_data.csv"
MAX_CHUNK_HOURS = 168
REQUEST_TIMEOUT = 30
MAX_RETRIES = 3
HOURLY_INTERVAL = "1H"  # Resample to hourly intervals

# 25 stations across Finland
STATION_IDS = [
    "101004",  # Helsinki-Vantaa
    "100968",  # Turku
    "101118",  # Jyvaskyla
    "100971",  # Tampere
    "101256",  # Kuopio
    "101799",  # Oulu
    "100946",  # Vaasa
    "101691",  # Rovaniemi
    "101104",  # Joensuu
    "100949",  # Kajaani
    "101846",  # Sodankyla
    "101570",  # Jokioinen
    "100908",  # Lahti
    "101932",  # Kokemaki
    "101267",  # Mikkeli
    "101339",  # Kauhava
    "101487",  # Ilomantsi
    "101152",  # Halli
    "101673",  # Lieksa
    "100762",  # Pori
    "101633",  # Seinajoki
    "101237",  # Lappeenranta
    "100756",  # Kouvola
    "101772",  # Kemi
    "101803", # Kuusamo
    "100756",  # Kouvola Anjala
    "101772",  # Kemi Ajos
    "101803",  # Kuusamo Lentoasema
    "101339",  # Kajaani Lentoasemass
    "101485"   # Joensuu Lentoasema
]

# FMI parameters
PARAM_MAP = {
    'wind_speed': 'ws_10min',
    'wind_direction': 'wd_10min',
    'temperature': 't2m',
    'humidity': 'rh',
    'air_pressure': 'p_sea'
}


def generate_time_chunks(start_str, end_str):
    """Generate time chunks of max 168 hours"""
    start_dt = datetime.strptime(start_str, '%Y-%m-%d')
    end_dt = datetime.strptime(end_str, '%Y-%m-%d')
    
    chunks = []
    current = start_dt
    
    while current < end_dt:
        chunk_end = min(current + timedelta(hours=MAX_CHUNK_HOURS), end_dt)
        chunks.append((current, chunk_end))
        current = chunk_end
    
    return chunks


def build_fmi_url(station_id, start_dt, end_dt):
    """Build FMI API request URL"""
    base_url = "https://opendata.fmi.fi/wfs"
    
    start_time = start_dt.strftime('%Y-%m-%dT%H:%M:%SZ')
    end_time = end_dt.strftime('%Y-%m-%dT%H:%M:%SZ')
    params_str = ','.join(PARAM_MAP.values())
    
    url = (f"{base_url}?"
           f"request=getFeature&"
           f"storedquery_id=fmi::observations::weather::multipointcoverage&"
           f"fmisid={station_id}&"
           f"starttime={start_time}&"
           f"endtime={end_time}&"
           f"parameters={params_str}")
    
    return url


def parse_fmi_xml(xml_text, station_id):
    """Parse FMI XML response"""
    try:
        root = ET.fromstring(xml_text)
        
        ns = {
            'gmlcov': 'http://www.opengis.net/gmlcov/1.0',
            'gml': 'http://www.opengis.net/gml/3.2'
        }
        
        # Extract timestamps
        positions_elem = root.find('.//gmlcov:positions', ns)
        if positions_elem is None or positions_elem.text is None:
            return pd.DataFrame()
        
        timestamps = []
        for line in positions_elem.text.strip().split('\n'):
            parts = line.strip().split()
            if len(parts) >= 3:
                timestamps.append(int(parts[2]))
        
        if not timestamps:
            return pd.DataFrame()
        
        # Extract values
        values_elem = root.find('.//gml:doubleOrNilReasonTupleList', ns)
        if values_elem is None or values_elem.text is None:
            return pd.DataFrame()
        
        observations = []
        for line in values_elem.text.strip().split('\n'):
            row = []
            for val in line.strip().split():
                try:
                    row.append(float(val))
                except ValueError:
                    row.append(np.nan)
            observations.append(row)
        
        # Create DataFrame
        df = pd.DataFrame(observations, columns=list(PARAM_MAP.keys()))
        df['station_id'] = station_id
        df['timestamp'] = pd.to_datetime(timestamps, unit='s', utc=True)
        
        return df[['station_id', 'timestamp'] + list(PARAM_MAP.keys())]
        
    except Exception:
        return pd.DataFrame()


def download_chunk(station_id, start_dt, end_dt):
    """Download one chunk with retry"""
    url = build_fmi_url(station_id, start_dt, end_dt)
    
    for attempt in range(MAX_RETRIES):
        try:
            response = requests.get(url, timeout=REQUEST_TIMEOUT)
            if response.status_code == 200:
                df = parse_fmi_xml(response.text, station_id)
                if not df.empty:
                    return df
            return None
        except:
            if attempt < MAX_RETRIES - 1:
                continue
    
    return None


def download_station(station_id, chunks):
    """Download all chunks for one station"""
    print(f"Downloading station {station_id}")
    
    data_parts = []
    success = 0
    
    for start_dt, end_dt in chunks:
        df = download_chunk(station_id, start_dt, end_dt)
        if df is not None and not df.empty:
            data_parts.append(df)
            success += 1
    
    if not data_parts:
        print(f"  No data for station {station_id}")
        return pd.DataFrame()
    
    df_station = pd.concat(data_parts, ignore_index=True)
    df_station = df_station.sort_values('timestamp').reset_index(drop=True)
    
    print(f"  Collected {len(df_station)} observations ({success}/{len(chunks)} chunks)")
    
    return df_station


def resample_to_hourly(df):
    """
    Resample data to regular hourly intervals for clean tabular format
    This ensures all stations have aligned timestamps
    """
    if df.empty:
        return df
    
    print("\nResampling to hourly intervals for clean format...")
    
    # Group by station
    resampled_parts = []
    
    for station_id in df['station_id'].unique():
        station_data = df[df['station_id'] == station_id].copy()
        
        # Set timestamp as index
        station_data = station_data.set_index('timestamp')
        
        # Resample to hourly using mean for numeric columns
        hourly = station_data.resample(HOURLY_INTERVAL).agg({
            'wind_speed': 'mean',
            'wind_direction': lambda x: np.degrees(np.arctan2(
                np.sin(np.radians(x)).mean(),
                np.cos(np.radians(x)).mean()
            )) % 360 if len(x) > 0 else np.nan,
            'temperature': 'mean',
            'humidity': 'mean',
            'air_pressure': 'mean'
        })
        
        # Reset index and add station_id
        hourly = hourly.reset_index()
        hourly['station_id'] = station_id
        
        # Remove rows with all NaN values
        hourly = hourly.dropna(how='all', subset=list(PARAM_MAP.keys()))
        
        resampled_parts.append(hourly)
    
    # Combine all stations
    df_resampled = pd.concat(resampled_parts, ignore_index=True)
    
    # Reorder columns
    df_resampled = df_resampled[['station_id', 'timestamp'] + list(PARAM_MAP.keys())]
    
    # Sort by timestamp then station for clean table format
    df_resampled = df_resampled.sort_values(['timestamp', 'station_id']).reset_index(drop=True)
    
    print(f"  Resampled to {len(df_resampled)} hourly observations")
    
    return df_resampled


def clean_data(df):
    """Clean and validate data"""
    if df.empty:
        return df
    
    print("\nCleaning data...")
    
    # Remove duplicates
    original = len(df)
    df = df.drop_duplicates(subset=['station_id', 'timestamp'], keep='first')
    removed = original - len(df)
    if removed > 0:
        print(f"  Removed {removed} duplicates")
    
    # Remove rows where all weather values are missing
    before = len(df)
    df = df.dropna(subset=list(PARAM_MAP.keys()), how='all')
    removed = before - len(df)
    if removed > 0:
        print(f"  Removed {removed} rows with no valid data")
    
    # Sort for clean table format
    df = df.sort_values(['timestamp', 'station_id']).reset_index(drop=True)
    
    return df


def filter_stations(df, min_obs=500):
    """Keep only stations with sufficient data"""
    if df.empty:
        return df
    
    print(f"\nFiltering stations (minimum {min_obs} observations)...")
    
    counts = df.groupby('station_id').size()
    valid = counts[counts >= min_obs].index.tolist()
    
    df_filtered = df[df['station_id'].isin(valid)].copy()
    
    print(f"  Kept {len(valid)}/{len(counts)} stations")
    
    for sid in sorted(valid):
        sdata = df_filtered[df_filtered['station_id'] == sid]
        missing = (sdata[list(PARAM_MAP.keys())].isnull().sum().sum() / 
                  (len(sdata) * len(PARAM_MAP))) * 100
        print(f"    {sid}: {len(sdata)} obs, {missing:.1f}% missing")
    
    return df_filtered


def save_csv(df, output_path):
    """Save to CSV"""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    
    # Round numeric columns for cleaner output
    numeric_cols = list(PARAM_MAP.keys())
    df[numeric_cols] = df[numeric_cols].round(2)
    
    df.to_csv(output, index=False)
    
    size = output.stat().st_size / 1024
    print(f"\nSaved to: {output.absolute()}")
    print(f"Size: {size:.1f} KB")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")


def print_summary(df):
    """Print data summary"""
    if df.empty:
        print("\nNo data")
        return
    
    print("\n" + "="*70)
    print("DATA SUMMARY")
    print("="*70)
    
    print(f"\nTime range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"Duration: {(df['timestamp'].max() - df['timestamp'].min()).days} days")
    
    print(f"\nStations: {df['station_id'].nunique()}")
    
    print(f"\nObservations per station:")
    for sid in sorted(df['station_id'].unique()):
        count = len(df[df['station_id'] == sid])
        print(f"  {sid}: {count}")
    
    print(f"\nMissing values:")
    for col in PARAM_MAP.keys():
        missing = df[col].isnull().sum()
        pct = (missing / len(df)) * 100
        print(f"  {col}: {missing} ({pct:.1f}%)")
    
    print(f"\nValue ranges:")
    for col in PARAM_MAP.keys():
        valid = df[col].dropna()
        if len(valid) > 0:
            print(f"  {col}: [{valid.min():.1f}, {valid.max():.1f}] (mean: {valid.mean():.1f})")
    
    print("="*70)


def main():
    """Main execution"""
    print("FMI Weather Data Collection - Clean Tabular Format")
    print("="*70)
    print(f"Date range: {START_DATE} to {END_DATE}")
    print(f"Stations: {len(STATION_IDS)}")
    print(f"Output: {OUTPUT_FILE}")
    print("="*70)
    
    # Generate chunks
    chunks = generate_time_chunks(START_DATE, END_DATE)
    print(f"\nTime chunks: {len(chunks)}")
    
    # Download all stations
    print("\nDownloading data...")
    all_data = []
    
    for station_id in STATION_IDS:
        df = download_station(station_id, chunks)
        if not df.empty:
            all_data.append(df)
    
    if not all_data:
        print("\nError: No data collected")
        return 1
    
    # Combine raw data
    print("\nCombining data...")
    df_raw = pd.concat(all_data, ignore_index=True)
    print(f"Total raw observations: {len(df_raw)}")
    
    # Resample to hourly for clean tabular format
    df_hourly = resample_to_hourly(df_raw)
    
    # Clean data
    df_clean = clean_data(df_hourly)
    
    # Filter quality stations
    df_final = filter_stations(df_clean, min_obs=500)
    
    if df_final.empty:
        print("\nError: No data after filtering")
        return 1
    
    # Save CSV
    save_csv(df_final, OUTPUT_FILE)
    
    # Print summary
    print_summary(df_final)
    
    print("\nCollection complete!")
    print("The CSV file has clean tabular format with aligned hourly timestamps.")
    
    return 0


if __name__ == '__main__':
    try:
        exit_code = main()
        sys.exit(exit_code)
    except KeyboardInterrupt:
        print("\n\nInterrupted")
        sys.exit(1)
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)