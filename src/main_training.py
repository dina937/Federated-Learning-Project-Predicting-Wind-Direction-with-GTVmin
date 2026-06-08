"""
main_training.py
================
Main training and evaluation pipeline for federated learning systems.

This script:
1. Defines 4 experimental systems (Baseline, Station A k-NN k=3, Station B k-NN k=5, Station C FC)
2. Runs training with alpha tuning for each system
3. Selects best alpha using validation RMSE
4. Evaluates on test set
5. Generates comparison plots
6. Saves results to CSV

Usage:
    python main_training.py
"""

import sys
import os
from pathlib import Path

# Ensure src is in path (we're already in src, so current dir is SRC_DIR)
SRC_DIR = Path(__file__).parent
sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd
from typing import Dict, List

# Import from src
from config import (
    ALPHA_VALUES, RANDOM_SEED, NUM_STATIONS, 
    DATA_PROCESSED_DIR, PLOT_DIR, RESULT_DIR,
    FMI_DATA_CSV
)
from trainer import GTVMinTrainer
from evaluation_util import save_predictions
from plotting import (
    plot_convergence, plot_predictions,
    plot_metric_comparison, plot_station_performance
)


def get_stations_from_csv(csv_path=None):
    """Load unique station IDs from FMI CSV file"""
    if csv_path is None:
        csv_path = str(FMI_DATA_CSV)
    
    try:
        df = pd.read_csv(csv_path)
        stations = sorted(df['station_id'].unique().tolist())
        print(f"  [OK] Loaded {len(stations)} unique stations")
        return stations
    except FileNotFoundError:
        print(f"  [WARNING] CSV not found, using default {NUM_STATIONS} stations")
        return list(range(NUM_STATIONS))
    except Exception as e:
        print(f"  [ERROR] Error reading CSV: {e}")
        return list(range(NUM_STATIONS))


def run_complete_pipeline():
    """
    Run complete training pipeline for all 4 systems
    
    Systems:
    1. Baseline (Local-Only): alpha=0.0, no graph
    2. Station A (k-NN k=3): alpha tuned with k-NN graph (k=3)
    3. Station B (k-NN k=5): alpha tuned with k-NN graph (k=5)
    4. Station C (Fully Connected): alpha tuned with fully connected graph
    """
    
    print("\n" + "="*80)
    print("  FEDERATED LEARNING: GTVMin Wind Direction Prediction")
    print("="*80)
    
    # Create output directories
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Get stations
    print("\n[0/5] Loading stations...")
    stations = get_stations_from_csv()
    
    # System configurations
    systems = {
        'Baseline (Local-Only)': {
            'graph_method': 'fully_connected',  # Not used for baseline
            'knn_k': None,
            'note': 'Local training only (alpha=0.0)'
        },
        'Station A (k-NN, k=3)': {
            'graph_method': 'k_nearest',
            'knn_k': 3,
            'note': 'k-NN graph tuned with ALPHA_VALUES'
        },
        'Station B (k-NN, k=5)': {
            'graph_method': 'k_nearest',
            'knn_k': 5,
            'note': 'k-NN graph tuned with ALPHA_VALUES'
        },
        'Station C (Fully Connected)': {
            'graph_method': 'fully_connected',
            'knn_k': None,
            'note': 'Fully connected tuned with ALPHA_VALUES'
        },
    }
    
    # Run training for each system
    print("\n" + "="*80)
    print("  TRAINING ALL SYSTEMS")
    print("="*80)
    
    all_results = {}
    all_best_alphas = {}
    
    for system_idx, (system_name, config) in enumerate(systems.items(), 1):
        print(f"\n[{system_idx}/4] {system_name}")
        print("-" * 80)
        print(f"  Config: {config['note']}")
        
        # For baseline, only use alpha=0.0
        if 'Baseline' in system_name:
            alpha_values = [0.0]
            print(f"  Alpha values: {alpha_values}")
        else:
            alpha_values = ALPHA_VALUES
            print(f"  Alpha values: {alpha_values}")
        
        # Create trainer
        trainer = GTVMinTrainer(
            station_ids=stations,
            graph_method=config['graph_method'],
            knn_k=config['knn_k'],
            alpha_values=alpha_values,
            alpha_local=1e-2,
            max_iterations=50,
            tolerance=1e-4,
            data_dir=str(SRC_DIR / 'fmi_preprocessed'),
            random_seed=RANDOM_SEED
        )
        
        # Train
        results = trainer.train()
        
        # Store results
        all_results[system_name] = {
            'trainer': trainer,
            'best_alpha': results['best_alpha'],
            'test_results': results['test_results'],
            'alpha_tuning': results['alpha_tuning'],
        }
        all_best_alphas[system_name] = results['best_alpha']
        
        print(f"\n  [OK] Best alpha: {results['best_alpha']}")
        print(f"    Val RMSE: {results['alpha_tuning'][results['best_alpha']]['rmse']:.4f}")
        print(f"    Test RMSE: {results['test_results']['aggregate']['rmse']:.4f}")
    
    # Print summary
    print("\n" + "="*80)
    print("  SUMMARY")
    print("="*80)
    
    for system_name, best_alpha in all_best_alphas.items():
        test_rmse = all_results[system_name]['test_results']['aggregate']['rmse']
        print(f"{system_name:<30} Best α={best_alpha:<6.2f}  Test RMSE={test_rmse:.4f}")
    
    # Save alpha tuning results
    print("\n[3/5] Saving alpha tuning results...")
    for system_name, data in all_results.items():
        alpha_tuning_df = pd.DataFrame(data['alpha_tuning']).T
        alpha_tuning_df.columns = ['rmse', 'mae', 'r2']
        alpha_tuning_df.to_csv(str(RESULT_DIR / f"{system_name.lower().replace(' ', '_').replace('(', '').replace(')', '')}_alpha_tuning.csv"))
    
    # Save best alpha values
    best_alpha_summary = pd.DataFrame([
        {'System': system_name, 'Best_Alpha': alpha}
        for system_name, alpha in all_best_alphas.items()
    ])
    best_alpha_summary.to_csv(str(RESULT_DIR / 'best_alpha_summary.csv'), index=False)
    print(f"  [OK] Saved to {RESULT_DIR / 'best_alpha_summary.csv'}")
    
    # Build comparison table
    print("\n[4/5] Building comparison table...")
    comparison_rows = []
    for system_name, data in all_results.items():
        agg_metrics = data['test_results']['aggregate']
        row = {
            'System': system_name,
            'Best_Alpha': data['best_alpha'],
            'RMSE': agg_metrics['rmse'],
            'MAE': agg_metrics['mae'],
            'R2': agg_metrics['r2'],
            'RMSE_Std': agg_metrics['rmse_std'],
            'RMSE_Min': agg_metrics['rmse_min'],
            'RMSE_Max': agg_metrics['rmse_max'],
        }
        comparison_rows.append(row)
    
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(str(RESULT_DIR / 'system_comparison.csv'), index=False)
    print(f"  [OK] Saved to {RESULT_DIR / 'system_comparison.csv'}")
    print("\n" + comparison_df.to_string(index=False))
    
    # Generate plots
    print("\n[5/5] Generating plots...")
    
    # Plot 1: System comparison
    try:
        plot_metric_comparison(comparison_df, output_path=str(PLOT_DIR / 'system_comparison.png'))
        print(f"  [OK] Saved system_comparison.png")
    except Exception as e:
        print(f"  ⚠ Could not generate system comparison plot: {e}")
    
    # Plot 2: Station performance for best system
    best_system_idx = comparison_df['RMSE'].idxmin()
    best_system_name = comparison_df.loc[best_system_idx, 'System']
    print(f"\n  Best performing system: {best_system_name}")
    
    best_system_data = all_results[best_system_name]
    try:
        plot_station_performance(
            best_system_data['test_results'],
            output_path=str(PLOT_DIR / 'station_performance_best_system.png')
        )
        print(f"  [OK] Saved station_performance_best_system.png")
    except Exception as e:
        print(f"  ⚠ Could not generate station performance plot: {e}")
    
    # Print final summary
    print("\n" + "="*80)
    print("  TRAINING COMPLETE")
    print("="*80)
    print(f"\nResults saved to: {RESULT_DIR}")
    print(f"Plots saved to:   {PLOT_DIR}")
    print(f"\nBest System: {best_system_name}")
    print(f"  Best Alpha: {best_system_data['best_alpha']}")
    print(f"  Test RMSE: {best_system_data['test_results']['aggregate']['rmse']:.4f}")
    print()
    
    return all_results, comparison_df, all_best_alphas


if __name__ == "__main__":
    np.random.seed(RANDOM_SEED)
    
    try:
        run_complete_pipeline()
    except Exception as e:
        print(f"\n[ERROR] Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
