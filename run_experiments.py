"""
Main experiment runner for federated learning wind direction prediction.

This script:
1. Loads preprocessed FMI weather data
2. Trains multiple FL systems with different configurations
3. Compares federated vs baseline approaches
4. Generates evaluation metrics and visualizations
"""

import numpy as np
from generate_data import load_data, generate_synthetic_weather_data, save_data
from federated_training import FederatedTrainer
from evaluation import (
    compare_systems, compute_station_statistics, 
    print_evaluation_summary, print_comparison,
    print_convergence_summary, save_predictions
)
from plotting import (
    plot_convergence, plot_training_curves, plot_predictions,
    plot_federated_graph, plot_metric_comparison, plot_station_performance
)
import os


def run_experiments():
    """
    Run complete federated learning experiments.
    """
    print("="*70)
    print("Federated Learning for Wind Direction Prediction")
    print("="*70)
    
    # Load data
    print("\n[1/6] Loading data...")
    try:
        data = load_data('weather_data.pkl')
    except FileNotFoundError:
        print("  Data file not found. Generating synthetic data...")
        data = generate_synthetic_weather_data(
            n_stations=10,
            n_samples=1000,
            n_features=8,
            noise_level=5.0,
            seed=42
        )
        save_data(data, 'weather_data.pkl')
    
    station_data = data['station_data']
    graph = data['graph']
    edge_weights = data['edge_weights']
    station_coords = data['station_coords']
    
    print(f"  Loaded {len(station_data)} stations")
    print(f"  Graph has {sum(len(v) for v in graph.values())//2} edges")
    
    # Create output directory
    os.makedirs('results', exist_ok=True)
    
    # Experiment configurations
    experiments = {
        'Local-Only Baseline': {
            'alpha': 0.0,
            'is_baseline': True
        },
        'GTVMin (alpha=0.01)': {
            'alpha': 0.01,
            'is_baseline': False
        },
        'GTVMin (alpha=0.1)': {
            'alpha': 0.1,
            'is_baseline': False
        },
        'GTVMin (alpha=1.0)': {
            'alpha': 1.0,
            'is_baseline': False
        }
    }
    
    results = {}
    training_results = {}
    
    # Run experiments
    print("\n[2/6] Training models...")
    for exp_name, config in experiments.items():
        print(f"\n  Training: {exp_name}")
        print(f"  " + "-"*60)
        
        trainer = FederatedTrainer(
            graph=graph,
            edge_weights=edge_weights,
            station_data=station_data,
            alpha=config['alpha'],
            max_iterations=50,
            tol=1e-4
        )
        
        if config['is_baseline']:
            train_res = trainer.train_local_only(verbose=False)
        else:
            train_res = trainer.train_federated(verbose=True)
            training_results[exp_name] = train_res
        
        # Evaluate on test set
        eval_res = trainer.evaluate(split='test')
        results[exp_name] = eval_res
        
        print_evaluation_summary(exp_name, eval_res)
        
        if not config['is_baseline']:
            print_convergence_summary(train_res)
    
    # Compare systems
    print("\n[3/6] Comparing systems...")
    comparison_df = compare_systems(results, split='test')
    print_comparison(comparison_df)
    comparison_df.to_csv('results/system_comparison.csv', index=False)
    
    # Generate plots
    print("\n[4/6] Generating convergence plots...")
    for exp_name, train_res in training_results.items():
        if 'convergence_history' in train_res:
            alpha_str = exp_name.split('alpha=')[1].rstrip(')')
            
            # Convergence plot
            plot_convergence(
                train_res['convergence_history'],
                output_path=f'results/convergence_alpha_{alpha_str}.png'
            )
            
            # Training curves
            plot_training_curves(
                train_res['train_losses'],
                train_res['val_losses'],
                output_path=f'results/training_curves_alpha_{alpha_str}.png'
            )
    
    print("\n[5/6] Generating prediction plots...")
    for exp_name, eval_res in results.items():
        exp_slug = exp_name.replace(' ', '_').replace('(', '').replace(')', '').replace('=', '')
        
        # Predictions scatter
        plot_predictions(
            eval_res,
            output_path=f'results/predictions_{exp_slug}.png'
        )
        
        # Station performance
        plot_station_performance(
            eval_res,
            output_path=f'results/station_performance_{exp_slug}.png'
        )
    
    # Comparison plots
    plot_metric_comparison(
        comparison_df,
        output_path='results/metric_comparison.png'
    )
    
    print("\n[6/6] Generating network visualization...")
    plot_federated_graph(
        graph=graph,
        edge_weights=edge_weights,
        station_coords=station_coords,
        output_path='results/federated_graph.png'
    )
    
    # Save detailed results
    print("\nSaving detailed results...")
    best_system = comparison_df.loc[comparison_df['RMSE'].idxmin(), 'System']
    print(f"  Best performing system: {best_system}")
    
    save_predictions(
        results[best_system],
        output_path='results/predictions_best_system.csv'
    )
    
    # Print final summary
    print("\n" + "="*70)
    print("Experiment Complete")
    print("="*70)
    print("\nKey Results:")
    print(f"  Best system: {best_system}")
    print(f"  Best RMSE: {comparison_df['RMSE'].min():.4f}")
    print(f"  Baseline RMSE: {results['Local-Only Baseline']['aggregate']['rmse']:.4f}")
    
    improvement = (results['Local-Only Baseline']['aggregate']['rmse'] - 
                  comparison_df['RMSE'].min())
    pct_improvement = 100 * improvement / results['Local-Only Baseline']['aggregate']['rmse']
    print(f"  Improvement: {improvement:.4f} ({pct_improvement:.2f}%)")
    
    print("\nOutput files saved to: ./results/")
    print("  - system_comparison.csv")
    print("  - convergence_alpha_*.png")
    print("  - training_curves_alpha_*.png")
    print("  - predictions_*.png")
    print("  - station_performance_*.png")
    print("  - metric_comparison.png")
    print("  - federated_graph.png")
    print("  - predictions_best_system.csv")


if __name__ == '__main__':
    run_experiments()
