"""
config.py
=========
Centralized configuration for GTVMin federated learning project.

All key hyperparameters, paths, and experiment settings are defined here
for easy modification and reproducibility.
"""

import os
from pathlib import Path

# ============================================================================
# PROJECT PATHS
# ============================================================================
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
PLOT_DIR = PROJECT_ROOT / "plot"
RESULT_DIR = PROJECT_ROOT / "result"
SRC_DIR = PROJECT_ROOT / "src"

# Create directories if they don't exist
for d in [DATA_RAW_DIR, DATA_PROCESSED_DIR, PLOT_DIR, RESULT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ============================================================================
# DATA CONFIGURATION
# ============================================================================

# Raw FMI data file (28 stations, May 2024 - May 2025)
FMI_DATA_CSV = DATA_RAW_DIR / "fmi_data_30.csv"

# Processed data files
CLEANED_DATA_CSV = DATA_PROCESSED_DIR / "cleaned_fmi_data.csv"
TRAIN_DATA_CSV = DATA_PROCESSED_DIR / "train_data.csv"
VAL_DATA_CSV = DATA_PROCESSED_DIR / "val_data.csv"
TEST_DATA_CSV = DATA_PROCESSED_DIR / "test_data.csv"
NORMALIZATION_PARAMS = DATA_PROCESSED_DIR / "normalization_params.csv"

# Synthetic data cache
SYNTHETIC_DATA_PICKLE = DATA_PROCESSED_DIR / "weather_data.pkl"

# ============================================================================
# GTVMin ALGORITHM PARAMETERS
# ============================================================================

# GTVMin regularization parameter - controls consensus strength
# alpha=0.0   : No federated learning (local-only baseline)
# alpha=0.1   : Light regularization
# alpha=0.5   : Medium regularization
# alpha=1.0   : Standard regularization
# alpha=5.0  : Strong regularization
# alpha=10.0  : Strong regularization
ALPHA_VALUES = [0.0, 0.1, 0.5, 1.0, 5.0, 10.0]
ALPHA_DEFAULT = 0.0  # Will be selected based on validation RMSE

# Ridge regression regularization strength (lambda in literature)
# Keeps regularizer small so GTVMin term dominates
RIDGE_LAMBDA = 1e-2

# Fixed-point iteration settings
MAX_ITERATIONS = 50
CONVERGENCE_TOLERANCE = 1e-4

# ============================================================================
# NETWORK & GRAPH CONFIGURATION
# ============================================================================


# For k-nearest neighbors
KNN_K = 3

# Edge weight method
# Options: 'uniform', 'inverse_distance', 'gaussian'
EDGE_WEIGHT_METHOD = 'uniform'

# ============================================================================
# TRAINING CONFIGURATION
# ============================================================================

# Number of stations to use
NUM_STATIONS = 21

# For synthetic data generation (if FMI CSV not available)
SYNTHETIC_N_SAMPLES = 1000  # samples per station
SYNTHETIC_N_FEATURES = 8     # input features
SYNTHETIC_NOISE_LEVEL = 5.0  # standard deviation of noise

# Train/Validation/Test split
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

# Random seed for reproducibility
RANDOM_SEED = 42

# ============================================================================
# VISUALIZATION CONFIGURATION
# ============================================================================

# DPI for saved figures
PLOT_DPI = 300

# Figure sizes (inches)
PLOT_FIGSIZE_SMALL = (10, 6)
PLOT_FIGSIZE_MEDIUM = (12, 8)
PLOT_FIGSIZE_LARGE = (16, 10)

# ============================================================================
# RESULTS CONFIGURATION
# ============================================================================

# Output file names
RESULTS_CSV = RESULT_DIR / "system_comparison.csv"
PREDICTIONS_CSV = RESULT_DIR / "predictions_best_system.csv"
CONVERGENCE_PLOTS_PREFIX = str(PLOT_DIR / "convergence_alpha_")
TRAINING_CURVES_PREFIX = str(PLOT_DIR / "training_curves_alpha_")
PREDICTIONS_PLOT_PREFIX = str(PLOT_DIR / "predictions_")
STATION_PERF_PLOT_PREFIX = str(PLOT_DIR / "station_performance_")

# ============================================================================
# EXPERIMENT DEFINITIONS
# ============================================================================

EXPERIMENTS = {
    'Baseline (Local-Only)': {
        'alpha': 0.0,
        'graph_method': None,
        'knn_k': None,
        'description': 'No federated learning, local training only'
    },
    'Station A (k-NN, k=3)': {
        'alpha': None,  # Will be tuned
        'graph_method': 'k_nearest',
        'knn_k': 3,
        'description': 'k-NN graph with k=3, alpha selected by validation RMSE'
    },
    'Station B (k-NN, k=5)': {
        'alpha': None,  # Will be tuned
        'graph_method': 'k_nearest',
        'knn_k': 5,
        'description': 'k-NN graph with k=5, alpha selected by validation RMSE'
    },

}

# ============================================================================
# FEATURE DEFINITIONS
# ============================================================================

# Base measurements from FMI
BASE_MEASUREMENTS = [
    "temperature",
    "humidity",
    "air_pressure",
    "wind_speed",
    "precipitation",
]

# Lag settings (hours) for feature engineering
LAGS = [1, 2, 3, 24]

# Rolling window settings (hours)
ROLLING_WINDOWS = [3, 24]

# ============================================================================
# PRINT CONFIGURATION
# ============================================================================

# Verbose output
VERBOSE = True

# Print settings per experiment
VERBOSE_CONVERGENCE = True
VERBOSE_EVALUATION = True
