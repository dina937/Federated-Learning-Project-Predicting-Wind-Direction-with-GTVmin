"""
FMI Weather Data Preprocessing for Federated Learning
Prepares dataset for wind direction prediction with GTVMin optimization
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


def load_data(file_path):
    """Load CSV file and return dataframe"""
    print(f"Loading data from: {file_path}")
    df = pd.read_csv(file_path)
    print(f"Initial shape: {df.shape}")
    return df


def inspect_data(df):
    """Inspect data quality and print summary"""
    print("\n" + "="*60)
    print("DATA INSPECTION")
    print("="*60)
    
    print(f"\nColumns: {list(df.columns)}")
    print(f"\nData types:\n{df.dtypes}")
    
    print(f"\nMissing values:")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    missing_df = pd.DataFrame({
        'count': missing,
        'percentage': missing_pct
    })
    print(missing_df[missing_df['count'] > 0])
    
    print(f"\nDuplicate rows: {df.duplicated().sum()}")
    print(f"\nUnique stations: {df['station_id'].nunique()}")
    
    return missing_df


def remove_duplicates(df):
    """Remove duplicate rows"""
    initial_rows = len(df)
    df = df.drop_duplicates()
    removed = initial_rows - len(df)
    if removed > 0:
        print(f"\nRemoved {removed} duplicate rows")
    return df


def handle_missing_values(df, threshold=0.5):
    """Handle missing values by removal or imputation"""
    print("\n" + "="*60)
    print("HANDLING MISSING VALUES")
    print("="*60)
    
    initial_rows = len(df)
    
    # Remove rows with missing station_id or timestamp
    df = df.dropna(subset=['station_id', 'timestamp'])
    
    # For weather features, drop rows with excessive missing values
    weather_cols = ['wind_speed', 'wind_direction', 'temperature', 'humidity', 'air_pressure']
    existing_weather_cols = [col for col in weather_cols if col in df.columns]
    
    # Drop rows where more than threshold of weather features are missing
    missing_count = df[existing_weather_cols].isnull().sum(axis=1)
    max_missing = int(len(existing_weather_cols) * threshold)
    df = df[missing_count <= max_missing]
    
    # For remaining missing values, use forward fill within each station
    for col in existing_weather_cols:
        df[col] = df.groupby('station_id')[col].ffill()
        df[col] = df.groupby('station_id')[col].bfill()
    
    # Drop any remaining rows with missing values
    df = df.dropna(subset=existing_weather_cols)
    
    final_rows = len(df)
    print(f"Rows removed due to missing values: {initial_rows - final_rows}")
    print(f"Remaining rows: {final_rows}")
    
    return df


def remove_invalid_values(df):
    """Remove physically impossible or extreme weather values"""
    print("\n" + "="*60)
    print("REMOVING INVALID VALUES")
    print("="*60)
    
    initial_rows = len(df)
    
    # Wind speed: non-negative, reasonable upper bound
    if 'wind_speed' in df.columns:
        invalid_wind = ((df['wind_speed'] < 0) | (df['wind_speed'] > 50))
        df = df[~invalid_wind]
        print(f"Removed {invalid_wind.sum()} rows with invalid wind speed")
    
    # Wind direction: 0-360 degrees
    if 'wind_direction' in df.columns:
        invalid_dir = ((df['wind_direction'] < 0) | (df['wind_direction'] > 360))
        df = df[~invalid_dir]
        print(f"Removed {invalid_dir.sum()} rows with invalid wind direction")
    
    # Temperature: reasonable range for Finland (-50 to +40 Celsius)
    if 'temperature' in df.columns:
        invalid_temp = ((df['temperature'] < -50) | (df['temperature'] > 40))
        df = df[~invalid_temp]
        print(f"Removed {invalid_temp.sum()} rows with invalid temperature")
    
    # Humidity: 0-100%
    if 'humidity' in df.columns:
        invalid_humid = ((df['humidity'] < 0) | (df['humidity'] > 100))
        df = df[~invalid_humid]
        print(f"Removed {invalid_humid.sum()} rows with invalid humidity")
    
    # Air pressure: typical range 950-1060 hPa (allowing for extreme weather)
    if 'air_pressure' in df.columns:
        invalid_press = ((df['air_pressure'] < 950) | (df['air_pressure'] > 1060))
        df = df[~invalid_press]
        print(f"Removed {invalid_press.sum()} rows with invalid air pressure")
    
    final_rows = len(df)
    print(f"Total rows removed: {initial_rows - final_rows}")
    print(f"Remaining rows: {final_rows}")
    
    return df


def process_timestamps(df):
    """Convert timestamps to datetime and sort chronologically"""
    print("\n" + "="*60)
    print("PROCESSING TIMESTAMPS")
    print("="*60)
    
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
    df = df.sort_values(['station_id', 'timestamp']).reset_index(drop=True)
    
    print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"Duration: {(df['timestamp'].max() - df['timestamp'].min()).days} days")
    
    return df


def create_time_features(df):
    """Create time-based features from timestamp"""
    print("\n" + "="*60)
    print("CREATING TIME FEATURES")
    print("="*60)
    
    df['hour'] = df['timestamp'].dt.hour
    df['day'] = df['timestamp'].dt.day
    df['month'] = df['timestamp'].dt.month
    df['day_of_year'] = df['timestamp'].dt.dayofyear
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    
    # Create season feature
    def get_season(month):
        if month in [12, 1, 2]:
            return 0  # Winter
        elif month in [3, 4, 5]:
            return 1  # Spring
        elif month in [6, 7, 8]:
            return 2  # Summer
        else:
            return 3  # Autumn
    
    df['season'] = df['month'].apply(get_season)
    
    # Create cyclical features for periodic data
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    
    # Wind direction cyclical features
    if 'wind_direction' in df.columns:
        df['wind_dir_sin'] = np.sin(np.radians(df['wind_direction']))
        df['wind_dir_cos'] = np.cos(np.radians(df['wind_direction']))
    
    print(f"Created time features: hour, day, month, season, cyclical encodings")
    
    return df


def filter_stations_by_observations(df, min_observations=1000):
    """Keep only stations with sufficient valid observations"""
    print("\n" + "="*60)
    print("FILTERING STATIONS")
    print("="*60)
    
    station_counts = df['station_id'].value_counts()
    valid_stations = station_counts[station_counts >= min_observations].index
    
    stations_before = df['station_id'].nunique()
    df = df[df['station_id'].isin(valid_stations)]
    stations_after = df['station_id'].nunique()
    
    stations_removed = stations_before - stations_after
    
    print(f"Minimum observations threshold: {min_observations}")
    print(f"Stations before filtering: {stations_before}")
    print(f"Stations after filtering: {stations_after}")
    print(f"Stations removed: {stations_removed}")
    
    if stations_removed > 0:
        removed_ids = set(station_counts.index) - set(valid_stations)
        print(f"Removed station IDs: {sorted(removed_ids)}")
    
    print(f"\nObservations per station:")
    station_summary = df.groupby('station_id').size().describe()
    print(station_summary)
    
    return df, stations_removed, stations_after


def normalize_features(df):
    """Normalize numerical weather features"""
    print("\n" + "="*60)
    print("NORMALIZING FEATURES")
    print("="*60)
    
    # Features to normalize (excluding cyclical and categorical)
    features_to_normalize = ['wind_speed', 'temperature', 'humidity', 'air_pressure']
    existing_features = [f for f in features_to_normalize if f in df.columns]
    
    # Store normalization parameters for later use
    normalization_params = {}
    
    for feature in existing_features:
        mean_val = df[feature].mean()
        std_val = df[feature].std()
        df[f'{feature}_normalized'] = (df[feature] - mean_val) / std_val
        normalization_params[feature] = {'mean': mean_val, 'std': std_val}
        print(f"{feature}: mean={mean_val:.2f}, std={std_val:.2f}")
    
    return df, normalization_params


def prepare_federated_data(df):
    """Prepare data structure for federated learning by station"""
    print("\n" + "="*60)
    print("PREPARING FEDERATED LEARNING STRUCTURE")
    print("="*60)
    
    # Group data by station (each station is a federated client)
    stations = sorted(df['station_id'].unique())
    federated_data = {}
    
    for station_id in stations:
        station_data = df[df['station_id'] == station_id].copy()
        federated_data[station_id] = station_data
        print(f"Station {station_id}: {len(station_data)} observations")
    
    print(f"\nTotal federated clients (stations): {len(federated_data)}")
    
    return federated_data


def split_data_chronologically(df, train_ratio=0.7, val_ratio=0.15):
    """Split data chronologically for each station"""
    print("\n" + "="*60)
    print("CHRONOLOGICAL DATA SPLITTING")
    print("="*60)
    
    test_ratio = 1 - train_ratio - val_ratio
    print(f"Split ratios - Train: {train_ratio}, Val: {val_ratio}, Test: {test_ratio}")
    
    train_list = []
    val_list = []
    test_list = []
    
    # Split each station's data chronologically
    for station_id in df['station_id'].unique():
        station_data = df[df['station_id'] == station_id].sort_values('timestamp')
        n = len(station_data)
        
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))
        
        train_list.append(station_data.iloc[:train_end])
        val_list.append(station_data.iloc[train_end:val_end])
        test_list.append(station_data.iloc[val_end:])
    
    train_df = pd.concat(train_list, ignore_index=True)
    val_df = pd.concat(val_list, ignore_index=True)
    test_df = pd.concat(test_list, ignore_index=True)
    
    print(f"\nTrain set: {len(train_df)} samples ({len(train_df)/len(df)*100:.1f}%)")
    print(f"Validation set: {len(val_df)} samples ({len(val_df)/len(df)*100:.1f}%)")
    print(f"Test set: {len(test_df)} samples ({len(test_df)/len(df)*100:.1f}%)")
    
    return train_df, val_df, test_df


def visualize_data(df, missing_df, output_dir):
    """Create visualization plots for data inspection"""
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Set style
    sns.set_style("whitegrid")
    
    # 1. Missing values summary
    if missing_df['count'].sum() > 0:
        fig, ax = plt.subplots(figsize=(10, 6))
        missing_data = missing_df[missing_df['count'] > 0]
        ax.barh(missing_data.index, missing_data['percentage'])
        ax.set_xlabel('Percentage Missing (%)')
        ax.set_title('Missing Values by Feature')
        plt.tight_layout()
        plt.savefig(output_dir / 'missing_values.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Saved: missing_values.png")
    
    # 2. Station observation counts
    fig, ax = plt.subplots(figsize=(12, 6))
    station_counts = df['station_id'].value_counts().sort_index()
    ax.bar(range(len(station_counts)), station_counts.values)
    ax.set_xlabel('Station Index')
    ax.set_ylabel('Number of Observations')
    ax.set_title('Observations per Station')
    ax.set_xticks(range(len(station_counts)))
    ax.set_xticklabels(station_counts.index, rotation=45)
    plt.tight_layout()
    plt.savefig(output_dir / 'station_counts.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: station_counts.png")
    
    # 3. Weather feature distributions
    weather_features = ['wind_speed', 'wind_direction', 'temperature', 'humidity', 'air_pressure']
    existing_features = [f for f in weather_features if f in df.columns]
    
    n_features = len(existing_features)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for idx, feature in enumerate(existing_features):
        axes[idx].hist(df[feature].dropna(), bins=50, edgecolor='black', alpha=0.7)
        axes[idx].set_xlabel(feature.replace('_', ' ').title())
        axes[idx].set_ylabel('Frequency')
        axes[idx].set_title(f'Distribution of {feature.replace("_", " ").title()}')
    
    # Hide unused subplots
    for idx in range(n_features, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'feature_distributions.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: feature_distributions.png")
    
    # 4. Temporal distribution
    fig, ax = plt.subplots(figsize=(14, 6))
    df['date'] = df['timestamp'].dt.date
    daily_counts = df.groupby('date').size()
    ax.plot(daily_counts.index, daily_counts.values)
    ax.set_xlabel('Date')
    ax.set_ylabel('Number of Observations')
    ax.set_title('Temporal Distribution of Observations')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_dir / 'temporal_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: temporal_distribution.png")
    
    # 5. Wind direction rose plot
    if 'wind_direction' in df.columns and 'wind_speed' in df.columns:
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection='polar')
        
        # Sample data for better visualization
        sample_size = min(10000, len(df))
        sample_df = df.sample(n=sample_size, random_state=42)
        
        theta = np.radians(sample_df['wind_direction'])
        r = sample_df['wind_speed']
        
        scatter = ax.scatter(theta, r, c=r, cmap='viridis', alpha=0.3, s=10)
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
        ax.set_title('Wind Direction and Speed Distribution', pad=20)
        plt.colorbar(scatter, label='Wind Speed (m/s)')
        plt.tight_layout()
        plt.savefig(output_dir / 'wind_rose.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Saved: wind_rose.png")
    
    print(f"\nAll visualizations saved to: {output_dir}")


def save_outputs(df, train_df, val_df, test_df, federated_data, normalization_params, output_dir):
    """Save cleaned and split datasets"""
    print("\n" + "="*60)
    print("SAVING OUTPUT FILES")
    print("="*60)
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save main cleaned dataset
    output_file = output_dir / 'cleaned_fmi_data.csv'
    df.to_csv(output_file, index=False)
    print(f"Saved: {output_file} ({len(df)} rows)")
    
    # Save train/val/test splits
    train_file = output_dir / 'train_data.csv'
    val_file = output_dir / 'val_data.csv'
    test_file = output_dir / 'test_data.csv'
    
    train_df.to_csv(train_file, index=False)
    val_df.to_csv(val_file, index=False)
    test_df.to_csv(test_file, index=False)
    
    print(f"Saved: {train_file} ({len(train_df)} rows)")
    print(f"Saved: {val_file} ({len(val_df)} rows)")
    print(f"Saved: {test_file} ({len(test_df)} rows)")
    
    # Save federated data (individual station files)
    federated_dir = output_dir / 'federated_stations'
    federated_dir.mkdir(parents=True, exist_ok=True)
    
    for station_id, station_data in federated_data.items():
        station_file = federated_dir / f'station_{station_id}.csv'
        station_data.to_csv(station_file, index=False)
    
    print(f"Saved {len(federated_data)} federated station files to: {federated_dir}")
    
    # Save normalization parameters
    params_file = output_dir / 'normalization_params.csv'
    params_df = pd.DataFrame(normalization_params).T
    params_df.to_csv(params_file)
    print(f"Saved: {params_file}")
    
    # Create summary report
    summary_file = output_dir / 'preprocessing_summary.txt'
    with open(summary_file, 'w') as f:
        f.write("FMI WEATHER DATA PREPROCESSING SUMMARY\n")
        f.write("="*60 + "\n\n")
        f.write(f"Processing date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"Total records: {len(df)}\n")
        f.write(f"Number of stations: {df['station_id'].nunique()}\n")
        f.write(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}\n")
        f.write(f"Duration: {(df['timestamp'].max() - df['timestamp'].min()).days} days\n\n")
        f.write(f"Train set: {len(train_df)} records\n")
        f.write(f"Validation set: {len(val_df)} records\n")
        f.write(f"Test set: {len(test_df)} records\n\n")
        f.write(f"Features: {list(df.columns)}\n\n")
        f.write("Stations:\n")
        for station_id in sorted(df['station_id'].unique()):
            count = len(df[df['station_id'] == station_id])
            f.write(f"  Station {station_id}: {count} observations\n")
    
    print(f"Saved: {summary_file}")
    
    return output_dir


def print_final_summary(initial_rows, final_rows, stations_removed, stations_kept):
    """Print final preprocessing summary"""
    print("\n" + "="*60)
    print("PREPROCESSING COMPLETE")
    print("="*60)
    print(f"\nRows before cleaning: {initial_rows:,}")
    print(f"Rows after cleaning: {final_rows:,}")
    print(f"Rows removed: {initial_rows - final_rows:,} ({(initial_rows-final_rows)/initial_rows*100:.2f}%)")
    print(f"\nStations removed: {stations_removed}")
    print(f"Stations kept: {stations_kept}")
    print(f"\nData retention rate: {final_rows/initial_rows*100:.2f}%")
    print("\nDataset is ready for:")
    print("  - Federated learning")
    print("  - GTVMin optimization")
    print("  - Wind direction prediction")
    print("="*60 + "\n")


def main():
    """Main preprocessing pipeline"""
    
    # Configuration
    input_file = 'D:/Responsible AI System Notes/Second Semester/Federated learning/PROJECT/fmi_weather_data.csv'
    output_dir = 'D:/Responsible AI System Notes/Second Semester/Federated learning/PROJECT/fmi_preprocessed'

    min_observations = 1000
    
    print("\n" + "="*60)
    print("FMI WEATHER DATA PREPROCESSING PIPELINE")
    print("="*60)
    
    # Load data
    df = load_datainput_file = load_data(input_file)
    initial_rows = len(df)
    
    # Inspect data
    missing_df = inspect_data(df)
    
    # Clean data
    df = remove_duplicates(df)
    df = handle_missing_values(df)
    df = remove_invalid_values(df)
    
    # Process timestamps
    df = process_timestamps(df)
    
    # Create time features
    df = create_time_features(df)
    
    # Filter stations
    df, stations_removed, stations_kept = filter_stations_by_observations(df, min_observations)
    
    # Normalize features
    df, normalization_params = normalize_features(df)
    
    # Prepare federated structure
    federated_data = prepare_federated_data(df)
    
    # Split data chronologically
    train_df, val_df, test_df = split_data_chronologically(df)
    
    # Visualize data
    visualize_data(df, missing_df, output_dir)
    
    # Save outputs
    output_path = save_outputs(df, train_df, val_df, test_df, federated_data, 
                               normalization_params, output_dir)
    
    # Print final summary
    final_rows = len(df)
    print_final_summary(initial_rows, final_rows, stations_removed, stations_kept)
    
    print(f"All outputs saved to: {output_path}")


if __name__ == "__main__":
    main()
