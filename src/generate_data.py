"""
Synthetic weather data generator for testing federated learning implementation.
This creates example data matching FMI weather station structure.
"""

import numpy as np
import pickle
from typing import Dict, List, Tuple


def generate_synthetic_weather_data(
    n_stations: int = 10,
    n_samples: int = 1000,
    n_features: int = 8,
    noise_level: float = 5.0,
    seed: int = 42
) -> Dict:
    """
    Generate synthetic weather data for federated learning.
    
    Args:
        n_stations: Number of weather stations
        n_samples: Number of hourly samples per station
        n_features: Number of input features
        noise_level: Std dev of observation noise
        seed: Random seed
        
    Returns:
        data_dict: Dictionary with station data and graph structure
    """
    np.random.seed(seed)
    
    # Generate station locations (lat, lon in degrees)
    station_coords = {}
    for i in range(n_stations):
        lat = 60.0 + np.random.uniform(-5, 5)  # Finnish latitudes
        lon = 25.0 + np.random.uniform(-5, 5)
        station_coords[i] = (lat, lon)
    
    # Generate global weather pattern (shared signal)
    t = np.linspace(0, 4 * np.pi, n_samples)
    global_pattern = 180 + 30 * np.sin(t) + 20 * np.cos(2 * t)
    
    # Generate station-specific data
    station_data = {}
    
    for station_id in range(n_stations):
        # Each station has local variation on global pattern
        local_shift = np.random.uniform(-20, 20)
        local_scale = np.random.uniform(0.8, 1.2)
        
        # Target: wind direction (0-360 degrees)
        y_base = global_pattern * local_scale + local_shift
        y = y_base + noise_level * np.random.randn(n_samples)
        
        # Keep in valid range
        y = np.mod(y, 360)
        
        # Features: lagged values + meteorological variables
        X = np.zeros((n_samples, n_features))
        
        # Lagged wind direction features
        X[1:, 0] = y[:-1]  # t-1
        X[2:, 1] = y[:-2]  # t-2
        X[6:, 2] = y[:-6]  # t-6
        
        # Synthetic meteorological features
        X[:, 3] = 15 + 5 * np.sin(t) + np.random.randn(n_samples)  # Temperature
        X[:, 4] = 70 + 10 * np.cos(t) + np.random.randn(n_samples)  # Humidity
        X[:, 5] = 1010 + 5 * np.sin(0.5 * t) + np.random.randn(n_samples)  # Pressure
        X[:, 6] = np.abs(3 + np.random.randn(n_samples))  # Wind speed
        X[:, 7] = np.sin(2 * np.pi * np.arange(n_samples) / 24)  # Hour of day
        
        # Remove initial samples with missing lags
        X = X[6:]
        y = y[6:]
        
        # Chronological split: 70% train, 15% val, 15% test
        n = len(y)
        n_train = int(0.70 * n)
        n_val = int(0.15 * n)
        
        X_train = X[:n_train]
        y_train = y[:n_train]
        
        X_val = X[n_train:n_train+n_val]
        y_val = y[n_train:n_train+n_val]
        
        X_test = X[n_train+n_val:]
        y_test = y[n_train+n_val:]
        
        # Normalize features (fit on train only)
        mean = X_train.mean(axis=0)
        std = X_train.std(axis=0) + 1e-8
        
        X_train = (X_train - mean) / std
        X_val = (X_val - mean) / std
        X_test = (X_test - mean) / std
        
        station_data[station_id] = {
            'X_train': X_train,
            'y_train': y_train,
            'X_val': X_val,
            'y_val': y_val,
            'X_test': X_test,
            'y_test': y_test,
            'coords': station_coords[station_id]
        }
    
    # Build federated graph based on distance
    def haversine_distance(coord1, coord2):
        """Compute distance in km."""
        lat1, lon1 = coord1
        lat2, lon2 = coord2
        
        dlat = np.radians(lat2 - lat1)
        dlon = np.radians(lon2 - lon1)
        
        a = np.sin(dlat/2)**2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon/2)**2
        c = 2 * np.arcsin(np.sqrt(a))
        
        return 6371 * c  # Earth radius in km
    
    # Connect stations within threshold distance
    distance_threshold = 300  # km
    graph = {i: [] for i in range(n_stations)}
    edge_weights = {}
    
    for i in range(n_stations):
        for j in range(i+1, n_stations):
            dist = haversine_distance(station_coords[i], station_coords[j])
            
            if dist < distance_threshold:
                graph[i].append(j)
                graph[j].append(i)
                
                # Edge weight: inverse distance (normalized later)
                edge_weights[(i, j)] = 1.0 / dist
    
    # Normalize edge weights so each station's outgoing weights sum to 1
    for station_id in range(n_stations):
        neighbors = graph[station_id]
        if neighbors:
            total_weight = sum(
                edge_weights[tuple(sorted([station_id, nid]))]
                for nid in neighbors
            )
            for nid in neighbors:
                key = tuple(sorted([station_id, nid]))
                edge_weights[key] /= total_weight
    
    return {
        'station_data': station_data,
        'graph': graph,
        'edge_weights': edge_weights,
        'station_coords': station_coords,
        'n_features': n_features
    }


def save_data(data_dict: Dict, filepath: str = 'weather_data.pkl'):
    """Save generated data to file."""
    with open(filepath, 'wb') as f:
        pickle.dump(data_dict, f)
    print(f"Data saved to {filepath}")


def load_data(filepath: str = 'weather_data.pkl') -> Dict:
    """Load data from file."""
    with open(filepath, 'rb') as f:
        data_dict = pickle.load(f)
    print(f"Data loaded from {filepath}")
    return data_dict


if __name__ == '__main__':
    # Generate and save synthetic data
    data = generate_synthetic_weather_data(
        n_stations=10,
        n_samples=1000,
        n_features=8,
        noise_level=5.0,
        seed=42
    )
    
    save_data(data, 'weather_data.pkl')
    
    # Print data summary
    print(f"\nData Summary:")
    print(f"  Number of stations: {len(data['station_data'])}")
    print(f"  Number of features: {data['n_features']}")
    print(f"  Graph edges: {sum(len(neighbors) for neighbors in data['graph'].values()) // 2}")
    
    print(f"\n  Sample station data shapes:")
    for sid in sorted(data['station_data'].keys())[:3]:
        sdata = data['station_data'][sid]
        print(f"    Station {sid}:")
        print(f"      Train: X={sdata['X_train'].shape}, y={sdata['y_train'].shape}")
        print(f"      Val:   X={sdata['X_val'].shape}, y={sdata['y_val'].shape}")
        print(f"      Test:  X={sdata['X_test'].shape}, y={sdata['y_test'].shape}")
