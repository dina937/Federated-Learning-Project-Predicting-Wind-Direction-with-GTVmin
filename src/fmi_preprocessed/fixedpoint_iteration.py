"""
Fixed-point iteration for GTVMin federated learning.
Implements: w^(i,t+1) = F^(i)(w^(1,t), ..., w^(n,t))
"""

import sys
import os
import numpy as np
from typing import Dict, List, Tuple

# Add parent directory to imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from local_model import LocalFederatedModel


class FixedPointIterator:
    """
    Implements synchronous fixed-point iteration for GTVMin optimization.
    
    At each iteration t:
    1. Each node i receives {w^(j,t)} from neighbors j in N(i)
    2. Each node i computes w^(i,t+1) = F^(i)(w^(1,t), ..., w^(n,t))
    3. All nodes synchronously update to t+1
    """
    
    def __init__(self, graph: Dict[int, List[int]], 
                 edge_weights: Dict[Tuple[int, int], float],
                 alpha: float,
                 max_iterations: int = 50,
                 tol: float = 1e-4):
        """
        Initialize fixed-point iterator.
        
        Args:
            graph: Adjacency list {station_id: [neighbor_ids]}
            edge_weights: Edge weights {(i, j): w_ij}
            alpha: GTVMin regularization parameter
            max_iterations: Maximum number of iterations
            tol: Convergence tolerance (parameter change threshold)
        """
        self.graph = graph
        self.edge_weights = edge_weights
        self.alpha = alpha
        self.max_iterations = max_iterations
        self.tol = tol
        
        # Get all station IDs
        self.station_ids = sorted(graph.keys())
        
        # Build neighbor weight dict for each station
        self.neighbor_weights = {}
        for station_id in self.station_ids:
            self.neighbor_weights[station_id] = {}
            for neighbor_id in graph[station_id]:
                key = tuple(sorted([station_id, neighbor_id]))
                if key in edge_weights:
                    self.neighbor_weights[station_id][neighbor_id] = edge_weights[key]
    
    def iterate_once(self, 
                     current_params: Dict[int, np.ndarray],
                     station_datasets: Dict[int, Tuple[np.ndarray, np.ndarray]],
                     feature_dim: int) -> Dict[int, np.ndarray]:
        """
        Execute one fixed-point iteration across all nodes.
        
        Synchronous update: all nodes compute new parameters simultaneously
        using current parameters from neighbors.
        
        Args:
            current_params: Current model parameters {station_id: w^(i,t)}
            station_datasets: Local training data {station_id: (X, y)}
            feature_dim: Number of features
            
        Returns:
            new_params: Updated parameters {station_id: w^(i,t+1)}
        """
        new_params = {}
        
        # Each station computes its update independently
        for station_id in self.station_ids:
            X_local, y_local = station_datasets[station_id]
            
            # Get neighbor parameters at current iteration
            neighbor_params = {}
            for neighbor_id in self.graph[station_id]:
                if neighbor_id in current_params:
                    neighbor_params[neighbor_id] = current_params[neighbor_id]
            
            # Create local model and fit using augmented data
            local_model = LocalFederatedModel(
                station_id=station_id,
                feature_dim=feature_dim,
                alpha=self.alpha
            )
            
            local_model.fit(
                X_local=X_local,
                y_local=y_local,
                neighbor_weights=self.neighbor_weights[station_id],
                neighbor_params=neighbor_params
            )
            
            # Store updated parameters
            new_params[station_id] = local_model.get_params()
        
        return new_params
    
    def check_convergence(self, 
                         params_old: Dict[int, np.ndarray],
                         params_new: Dict[int, np.ndarray]) -> Tuple[bool, float]:
        """
        Check if fixed-point iteration has converged.
        
        Convergence criterion: max ||w^(i,t+1) - w^(i,t)|| < tol
        
        Args:
            params_old: Parameters at iteration t
            params_new: Parameters at iteration t+1
            
        Returns:
            converged: True if converged
            max_change: Maximum parameter change across all nodes
        """
        max_change = 0.0
        
        for station_id in self.station_ids:
            change = np.linalg.norm(params_new[station_id] - params_old[station_id])
            max_change = max(max_change, change)
        
        converged = max_change < self.tol
        return converged, max_change
    
    def run(self, 
            station_datasets: Dict[int, Tuple[np.ndarray, np.ndarray]],
            feature_dim: int,
            verbose: bool = True) -> Dict:
        """
        Run complete fixed-point iteration until convergence.
        
        Args:
            station_datasets: Local training data {station_id: (X, y)}
            feature_dim: Number of features
            verbose: Print iteration progress
            
        Returns:
            results: Dictionary containing:
                - final_params: Final model parameters
                - param_history: Parameter evolution over iterations
                - convergence_history: Max parameter change per iteration
                - converged: Whether iteration converged
                - num_iterations: Number of iterations executed
        """
        # Initialize parameters (zeros)
        current_params = {
            station_id: np.zeros(feature_dim)
            for station_id in self.station_ids
        }
        
        param_history = [current_params.copy()]
        convergence_history = []
        
        if verbose:
            print(f"Starting fixed-point iteration (alpha={self.alpha})")
            print(f"Convergence tolerance: {self.tol}")
            print(f"Max iterations: {self.max_iterations}")
        
        for iteration in range(self.max_iterations):
            # Execute one iteration
            new_params = self.iterate_once(
                current_params=current_params,
                station_datasets=station_datasets,
                feature_dim=feature_dim
            )
            
            # Check convergence
            converged, max_change = self.check_convergence(current_params, new_params)
            convergence_history.append(max_change)
            
            if verbose:
                print(f"Iteration {iteration+1}: max_change = {max_change:.6f}")
            
            # Update parameters
            current_params = new_params
            param_history.append(current_params.copy())
            
            if converged:
                if verbose:
                    print(f"Converged after {iteration+1} iterations")
                break
        else:
            if verbose:
                print(f"Reached maximum iterations ({self.max_iterations})")
        
        return {
            'final_params': current_params,
            'param_history': param_history,
            'convergence_history': convergence_history,
            'converged': converged,
            'num_iterations': len(convergence_history)
        }
