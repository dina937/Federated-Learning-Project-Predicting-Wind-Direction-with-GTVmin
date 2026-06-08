"""
Plotting utilities for federated learning experiments.
"""

import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from typing import Dict, List, Tuple


def plot_convergence(convergence_history: List[float], 
                    output_path: str = 'convergence.png'):
    """
    Plot parameter change over iterations.
    
    Args:
        convergence_history: List of max parameter changes per iteration
        output_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    iterations = range(1, len(convergence_history) + 1)
    ax.plot(iterations, convergence_history, 'b-', linewidth=2, marker='o')
    
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Max Parameter Change', fontsize=12)
    ax.set_title('Fixed-Point Iteration Convergence', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Convergence plot saved to {output_path}")


def plot_training_curves(train_losses: List[float], 
                        val_losses: List[float],
                        output_path: str = 'training_curves.png'):
    """
    Plot training and validation loss over iterations.
    
    Args:
        train_losses: Training losses per iteration
        val_losses: Validation losses per iteration
        output_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    iterations = range(len(train_losses))
    ax.plot(iterations, train_losses, 'b-', linewidth=2, label='Training Loss', marker='o')
    ax.plot(iterations, val_losses, 'r-', linewidth=2, label='Validation Loss', marker='s')
    
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Mean Squared Error', fontsize=12)
    ax.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Training curves saved to {output_path}")


def plot_predictions(results: Dict, 
                    station_ids: List[int] = None,
                    output_path: str = 'predictions.png'):
    """
    Plot actual vs predicted values for selected stations.
    
    Args:
        results: Evaluation results with predictions
        station_ids: List of stations to plot (None for first 4)
        output_path: Path to save figure
    """
    if station_ids is None:
        station_ids = sorted(list(results['station_metrics'].keys()))[:4]
    
    n_stations = len(station_ids)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, station_id in enumerate(station_ids):
        if idx >= 4:
            break
            
        metrics = results['station_metrics'][station_id]
        y_true = metrics['targets']
        y_pred = metrics['predictions']
        
        ax = axes[idx]
        
        # Scatter plot
        ax.scatter(y_true, y_pred, alpha=0.5, s=20)
        
        # Perfect prediction line
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Fit')
        
        ax.set_xlabel('Actual Wind Direction', fontsize=10)
        ax.set_ylabel('Predicted Wind Direction', fontsize=10)
        ax.set_title(f'Station {station_id} (RMSE={metrics["rmse"]:.2f})', fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Predictions plot saved to {output_path}")


def plot_federated_graph(graph: Dict[int, List[int]],
                        edge_weights: Dict[Tuple[int, int], float],
                        station_coords: Dict[int, Tuple[float, float]] = None,
                        output_path: str = 'federated_graph.png'):
    """
    Visualize federated network structure.
    
    Args:
        graph: Adjacency list {station_id: [neighbor_ids]}
        edge_weights: Edge weights {(i, j): w_ij}
        station_coords: Geographic coordinates {station_id: (lat, lon)}
        output_path: Path to save figure
    """
    G = nx.Graph()
    
    # Add nodes
    for station_id in graph.keys():
        G.add_node(station_id)
    
    # Add edges
    for station_id, neighbors in graph.items():
        for neighbor_id in neighbors:
            if station_id < neighbor_id:  # Add each edge once
                key = (station_id, neighbor_id)
                weight = edge_weights.get(key, 1.0)
                G.add_edge(station_id, neighbor_id, weight=weight)
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Layout
    if station_coords is not None:
        # Use geographic coordinates
        pos = {sid: (lon, lat) for sid, (lat, lon) in station_coords.items()}
    else:
        # Use spring layout
        pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
    
    # Draw nodes
    nx.draw_networkx_nodes(G, pos, node_color='lightblue', 
                          node_size=800, alpha=0.9, ax=ax)
    
    # Draw edges with varying thickness based on weight
    edges = G.edges()
    weights = [G[u][v]['weight'] for u, v in edges]
    max_weight = max(weights) if weights else 1.0
    widths = [3 * w / max_weight for w in weights]
    
    nx.draw_networkx_edges(G, pos, width=widths, alpha=0.5, ax=ax)
    
    # Draw labels
    nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold', ax=ax)
    
    ax.set_title('Federated Learning Network Structure', fontsize=14, fontweight='bold')
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Network graph saved to {output_path}")


def plot_metric_comparison(comparison_df, output_path: str = 'metric_comparison.png'):
    """
    Bar plot comparing metrics across systems.
    
    Args:
        comparison_df: DataFrame with system comparisons
        output_path: Path to save figure
    """
    metrics = ['MAE', 'RMSE', 'R2']
    n_metrics = len(metrics)
    
    fig, axes = plt.subplots(1, n_metrics, figsize=(15, 5))
    
    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        
        systems = comparison_df['System']
        values = comparison_df[metric]
        
        colors = ['blue', 'green', 'orange', 'red'][:len(systems)]
        ax.bar(range(len(systems)), values, color=colors, alpha=0.7)
        
        ax.set_xticks(range(len(systems)))
        ax.set_xticklabels(systems, rotation=45, ha='right')
        ax.set_ylabel(metric, fontsize=11)
        ax.set_title(f'{metric} Comparison', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Metric comparison saved to {output_path}")


def plot_station_performance(results: Dict, output_path: str = 'station_performance.png'):
    """
    Bar plot of per-station RMSE.
    
    Args:
        results: Evaluation results
        output_path: Path to save figure
    """
    station_ids = []
    rmse_values = []
    
    for station_id, metrics in sorted(results['station_metrics'].items()):
        station_ids.append(str(station_id))
        rmse_values.append(metrics['rmse'])
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x_pos = range(len(station_ids))
    ax.bar(x_pos, rmse_values, color='steelblue', alpha=0.7)
    
    ax.set_xticks(x_pos)
    ax.set_xticklabels(station_ids, rotation=45, ha='right')
    ax.set_xlabel('Station ID', fontsize=12)
    ax.set_ylabel('RMSE', fontsize=12)
    ax.set_title('Per-Station Performance', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Station performance plot saved to {output_path}")
