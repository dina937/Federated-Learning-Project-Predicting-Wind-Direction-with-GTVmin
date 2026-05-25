#!/usr/bin/env python3
"""
FMI Weather Data Collection Script
Clean implementation without decorative symbols
Collects 1 year of weather data with 5-hour aggregation
"""

import argparse
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Tuple, Optional

try:
    import requests
    import pandas as pd
    import numpy as np
    from xml.etree import ElementTree as ET
    from concurrent.futures import ThreadPoolExecutor, as_completed
except ImportError as e:
    print(f"Missing required package: {e}")
    print("Install with: pip install requests pandas numpy")
    sys.exit(1)


# Configuration
FMI_API_URL = "https://opendata.fmi.fi/wfs"
MAX_CHUNK_HOURS = 168
AGGREGATION_HOURS = 5
REQUEST_TIMEOUT = 30
MAX_RETRIES = 3
RETRY_DELAY = 2

FMI_PARAMS = {
    'wind_speed': 'ws_10min',
    'wind_direction': 'wd_10min',
    'temperature': 't2m',
    'humidity': 'rh',
    'pressure': 'p_sea'
}


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Download FMI weather data',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
  python %(prog)s --stations 101004,100968,101118 --start 2024-05-01 --end 2025-05-01 --output data.csv
        """
    )
    
    parser.add_argument('--stations', type=str, required=True,
                       help='Comma-separated station IDs (e.g., 101004,100968)')
    parser.add_argument('--start', type=str, required=True,
                       help='Start date YYYY-MM-DD (e.g., 2024-05-01)')
    parser.add_argument('--end', type=str, required=True,
                       help='End date YYYY-MM-DD (e.g., 2025-05-01)')
    parser.add_argument('--output', type=str, default='fmi_weather.csv',
                       help='Output CSV path (default: fmi_weather.csv)')
    parser.add_argument('--parallel', type=int, default=5,
                       help='Parallel workers (default: 5)')
    parser.add_argument('--min-completeness', type=float, default=0.75,
                       help='Min data quality 0-1 (default: 0.75)')
    
    return parser.parse_args()


def validate_dates(start_str: str, end_str: str) -> Tuple[datetime, datetime]:
    """Validate and parse dates"""
    try:
        start_dt = datetime.strptime(start_str, '%Y-%m-%d')
        end_dt = datetime.strptime(end_str, '%Y-%m-%d')
    except ValueError:
        raise ValueError("Invalid date format. Use YYYY-MM-DD")
    
    if start_dt >= end_dt:
        raise ValueError("Start date must be before end date")
    
    return start_dt, end_dt


def generate_chunks(start_dt: datetime, end_dt: datetime) -> List[Tuple[datetime, datetime]]:
    """Generate time chunks of max 168 hours"""
    chunks = []
    current = start_dt
    
    while current < end_dt:
        chunk_end = min(current + timedelta(hours=MAX_CHUNK_HOURS), end_dt)
        chunks.append((current, chunk_end))
        current = chunk_end
    
    return chunks


def build_url(station_id: str, start_dt: datetime, end_dt: datetime) -> str:
    """Build FMI API URL"""
    start_time = start_dt.strftime('%Y-%m-%dT%H:%M:%SZ')
    end_time = end_dt.strftime('%Y-%m-%dT%H:%M:%SZ')
    parameters = ','.join(FMI_PARAMS.values())
    
    params = {
        'request': 'getFeature',
        'storedquery_id': 'fmi::observations::weather::multipointcoverage',
        'fmisid': station_id,
        'starttime': start_time,
        'endtime': end_time,
        'parameters': parameters
    }
    
    query = '&'.join([f"{k}={v}" for k, v in params.items()])
    return f"{FMI_API_URL}?{query}"


def parse_xml(xml_content: str, station_id: str) -> pd.DataFrame:
    """Parse FMI XML response"""
    try:
        root = ET.fromstring(xml_content)
        
        ns = {
            'gmlcov': 'http://www.opengis.net/gmlcov/1.0',
            'gml': 'http://www.opengis.net/gml/3.2'
        }
        
        # Get timestamps
        positions = root.find('.//gmlcov:positions', ns)
        if positions is None or positions.text is None:
            return pd.DataFrame()
        
        timestamps = []
        for pos in positions.text.strip().split('\n'):
            parts = pos.strip().split()
            if len(parts) >= 3:
                timestamps.append(int(parts[2]))
        
        if not timestamps:
            return pd.DataFrame()
        
        # Get values
        values_elem = root.find('.//gml:doubleOrNilReasonTupleList', ns)
        if values_elem is None or values_elem.text is None:
            return pd.DataFrame()
        
        data = []
        for row in values_elem.text.strip().split('\n'):
            vals = []
            for v in row.strip().split():
                try:
                    vals.append(float(v))
                except ValueError:
                    vals.append(np.nan)
            data.append(vals)
        
        df = pd.DataFrame(data, columns=list(FMI_PARAMS.keys()))
        df['station_id'] = station_id
        df['timestamp'] = pd.to_datetime(timestamps, unit='s', utc=True)
        
        return df[['station_id', 'timestamp'] + list(FMI_PARAMS.keys())]
        
    except Exception:
        return pd.DataFrame()


def download_chunk(station_id: str, start: datetime, end: datetime) -> Optional[pd.DataFrame]:
    """Download single chunk with retry"""
    url = build_url(station_id, start, end)
    
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.get(url, timeout=REQUEST_TIMEOUT)
            if resp.status_code == 200:
                df = parse_xml(resp.text, station_id)
                if not df.empty:
                    return df
            time.sleep(RETRY_DELAY)
        except (requests.Timeout, requests.RequestException):
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY)
    
    return None


def download_station(station_id: str, start_dt: datetime, end_dt: datetime) -> pd.DataFrame:
    """Download all chunks for one station"""
    chunks = generate_chunks(start_dt, end_dt)
    data_parts = []
    success = 0
    
    for chunk_start, chunk_end in chunks:
        df = download_chunk(station_id, chunk_start, chunk_end)
        if df is not None:
            data_parts.append(df)
            success += 1
    
    if not data_parts:
        return pd.DataFrame()
    
    result = pd.concat(data_parts, ignore_index=True)
    result = result.sort_values('timestamp').reset_index(drop=True)
    
    print(f"Station {station_id}: {len(result)} obs ({success}/{len(chunks)} chunks)")
    
    return result


def download_all(station_ids: List[str], start_dt: datetime, end_dt: datetime, 
                 workers: int) -> pd.DataFrame:
    """Download all stations in parallel"""
    print(f"Downloading {len(station_ids)} stations from {start_dt.date()} to {end_dt.date()}")
    
    all_data = []
    
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(download_station, sid, start_dt, end_dt): sid 
            for sid in station_ids
        }
        
        completed = 0
        for future in as_completed(futures):
            completed += 1
            try:
                df = future.result()
                if not df.empty:
                    all_data.append(df)
                print(f"Progress: {completed}/{len(station_ids)}")
            except Exception as e:
                sid = futures[future]
                print(f"Error station {sid}: {e}")
    
    if not all_data:
        return pd.DataFrame()
    
    result = pd.concat(all_data, ignore_index=True)
    print(f"Total: {len(result)} raw observations, {result['station_id'].nunique()} stations")
    
    return result


def aggregate_data(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate to 5-hour intervals"""
    if df.empty:
        return df
    
    print(f"Aggregating to {AGGREGATION_HOURS}-hour intervals")
    
    df = df.copy()
    df['interval'] = df['timestamp'].dt.floor(f'{AGGREGATION_HOURS}H')
    
    # Circular mean for wind direction
    df['wd_sin'] = np.sin(np.radians(df['wind_direction']))
    df['wd_cos'] = np.cos(np.radians(df['wind_direction']))
    
    agg = df.groupby(['station_id', 'interval']).agg({
        'wind_speed': 'mean',
        'temperature': 'mean',
        'humidity': 'mean',
        'pressure': 'mean',
        'wd_sin': 'mean',
        'wd_cos': 'mean'
    }).reset_index()
    
    agg['wind_direction'] = np.degrees(np.arctan2(agg['wd_sin'], agg['wd_cos'])) % 360
    agg = agg.drop(columns=['wd_sin', 'wd_cos'])
    agg = agg.rename(columns={'interval': 'timestamp'})
    
    result = agg[['station_id', 'timestamp', 'wind_speed', 'wind_direction',
                  'temperature', 'humidity', 'pressure']]
    
    print(f"Aggregated to {len(result)} observations")
    
    return result


def filter_quality(df: pd.DataFrame, min_complete: float) -> pd.DataFrame:
    """Keep only high-quality stations"""
    if df.empty:
        return df
    
    print(f"Filtering stations (min completeness: {min_complete})")
    
    time_range = (df['timestamp'].max() - df['timestamp'].min()).total_seconds() / 3600
    expected = int(time_range / AGGREGATION_HOURS) + 1
    
    counts = df.groupby('station_id').size()
    completeness = counts / expected
    valid = completeness[completeness >= min_complete].index.tolist()
    
    print(f"Kept {len(valid)}/{len(counts)} stations")
    
    if not valid:
        return df
    
    result = df[df['station_id'].isin(valid)].copy()
    
    for sid in sorted(valid):
        sdata = result[result['station_id'] == sid]
        missing = (sdata.isnull().sum().sum() / (len(sdata) * len(FMI_PARAMS))) * 100
        print(f"  {sid}: {len(sdata)} obs, {missing:.1f}% missing")
    
    return result


def save_csv(df: pd.DataFrame, path: str):
    """Save to CSV"""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    
    size_kb = output.stat().st_size / 1024
    print(f"\nSaved: {output.absolute()}")
    print(f"Size: {size_kb:.1f} KB")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} cols")


def print_summary(df: pd.DataFrame):
    """Print data summary"""
    if df.empty:
        return
    
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    print(f"\nTime: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"Duration: {(df['timestamp'].max() - df['timestamp'].min()).days} days")
    print(f"Stations: {df['station_id'].nunique()}")
    
    print(f"\nMissing (%):")
    missing = (df.isnull().sum() / len(df) * 100).round(1)
    for col in FMI_PARAMS.keys():
        print(f"  {col}: {missing[col]}%")
    
    print(f"\nRanges:")
    for col in FMI_PARAMS.keys():
        print(f"  {col}: [{df[col].min():.1f}, {df[col].max():.1f}]")
    
    print("="*60)


def main():
    """Main function"""
    try:
        args = parse_arguments()
        
        # Parse inputs
        station_ids = [s.strip() for s in args.stations.split(',')]
        print(f"Stations: {len(station_ids)}")
        
        start_dt, end_dt = validate_dates(args.start, args.end)
        
        # Download
        df_raw = download_all(station_ids, start_dt, end_dt, args.parallel)
        
        if df_raw.empty:
            print("No data downloaded")
            return 1
        
        # Process
        df_agg = aggregate_data(df_raw)
        df_clean = filter_quality(df_agg, args.min_completeness)
        
        if df_clean.empty:
            print("No data after filtering")
            return 1
        
        # Save
        save_csv(df_clean, args.output)
        print_summary(df_clean)
        
        print("\nComplete")
        return 0
        
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        return 1
    except Exception as e:
        print(f"Error: {e}")
        return 1


if __name__ == '__main__':
    sys.exit(main())
