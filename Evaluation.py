"""
Federated training orchestrator for GTVMin weather forecasting.
Coordinates fixed-point iteration and model evaluation.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from local_model import LocalFederatedModel, LocalOnlyModel
from fixedpoint_iteration import FixedPointIterator


class FederatedTrainer:
    """
    Orchestrates federated learning across weather stations.
    """
    
    def __init__(self, 
                 graph: Dict[int, List[int]],
                 edge_weights: Dict[Tuple[int, int], float],
                 station_data: Dict[int, Dict],
                 alpha: float,
                 max_iterations: int = 50,
                 tol: float = 1e-4):
        """
        Initialize federated trainer.
        
        Args:
            graph: Station adjacency {station_id: [neighbor_ids]}
            edge_weights: Edge weights {(i, j): w_ij}
            station_data: Local datasets {station_id: {
                'X_train': np.ndarray,
                'y_train': np.ndarray,
                'X_val': np.ndarray,
                'y_val': np.ndarray,
                'X_test': np.ndarray,
                'y_test': np.ndarray
            }}
            alpha: GTVMin regularization parameter
            max_iterations: Maximum iterations
            tol: Convergence tolerance
        """
        self.graph = graph
        self.edge_weights = edge_weights
        self.station_data = station_data
        self.alpha = alpha
        self.max_iterations = max_iterations
        self.tol = tol
        
        self.station_ids = sorted(graph.keys())
        
        # Infer feature dimension from first station
        first_station = self.station_ids[0]
        self.feature_dim = station_data[first_station]['X_train'].shape[1]
        
        # Models for each station
        self.models = {}
        
    def train_federated(self, verbose: bool = True) -> Dict:
        """
        Train federated models using fixed-point iteration.
        
        Returns:
            training_results: Dictionary with training history and metrics
        """
        # Prepare training datasets
        train_datasets = {
            sid: (self.station_data[sid]['X_train'], 
                  self.station_data[sid]['y_train'])
            for sid in self.station_ids
        }
        
        # Initialize fixed-point iterator
        iterator = FixedPointIterator(
            graph=self.graph,
            edge_weights=self.edge_weights,
            alpha=self.alpha,
            max_iterations=self.max_iterations,
            tol=self.tol
        )
        
        # Run fixed-point iteration
        iteration_results = iterator.run(
            station_datasets=train_datasets,
            feature_dim=self.feature_dim,
            verbose=verbose
        )
        
        # Build final models from converged parameters
        final_params = iteration_results['final_params']
        for station_id in self.station_ids:
            model = LocalFederatedModel(
                station_id=station_id,
                feature_dim=self.feature_dim,
                alpha=self.alpha
            )
            # Set parameters directly
            model.coef_ = final_params[station_id]
            model.intercept_ = 0.0  # Refit will set proper intercept
            
            # Final fit to get intercept
            X_train = self.station_data[station_id]['X_train']
            y_train = self.station_data[station_id]['y_train']
            
            neighbor_params = {
                nid: final_params[nid] 
                for nid in self.graph[station_id]
            }
            neighbor_weights = {
                nid: self.edge_weights[tuple(sorted([station_id, nid]))]
                for nid in self.graph[station_id]
            }
            
            model.fit(X_train, y_train, neighbor_weights, neighbor_params)
            self.models[station_id] = model
        
        # Compute losses over iterations
        train_losses_history = []
        val_losses_history = []
        
        for params in iteration_results['param_history']:
            train_loss = self._compute_network_loss(params, 'train')
            val_loss = self._compute_network_loss(params, 'val')
            train_losses_history.append(train_loss)
            val_losses_history.append(val_loss)
        
        return {
            'models': self.models,
            'final_params': final_params,
            'param_history': iteration_results['param_history'],
            'convergence_history': iteration_results['convergence_history'],
            'train_losses': train_losses_history,
            'val_losses': val_losses_history,
            'converged': iteration_results['converged'],
            'num_iterations': iteration_results['num_iterations']
        }
    
    def train_local_only(self, verbose: bool = True) -> Dict:
        """
        Train baseline local-only models (no federated learning).
        
        Returns:
            training_results: Dictionary with models and metrics
        """
        if verbose:
            print("Training local-only baseline models")
        
        models = {}
        for station_id in self.station_ids:
            X_train = self.station_data[station_id]['X_train']
            y_train = self.station_data[station_id]['y_train']
            
            model = LocalOnlyModel(
                station_id=station_id,
                feature_dim=self.feature_dim
            )
            model.fit(X_train, y_train)
            models[station_id] = model
            
            if verbose:
                train_loss = model.compute_loss(X_train, y_train)
                print(f"  Station {station_id}: train_loss = {train_loss:.4f}")
        
        self.models = models
        return {'models': models}
    
    def _compute_network_loss(self, params: Dict[int, np.ndarray], 
                              split: str) -> float:
        """
        Compute average loss across all stations.
        
        Args:
            params: Model parameters {station_id: coef}
            split: 'train', 'val', or 'test'
            
        Returns:
            avg_loss: Average MSE across stations
        """
        losses = []
        for station_id in self.station_ids:
            X = self.station_data[station_id][f'X_{split}']
            y = self.station_data[station_id][f'y_{split}']
            
            # Simple linear prediction (no intercept for intermediate iterations)
            y_pred = X @ params[station_id]
            loss = np.mean((y - y_pred) ** 2)
            losses.append(loss)
        
        return np.mean(losses)
    
    def evaluate(self, split: str = 'test') -> Dict:
        """
        Evaluate trained models on specified data split.
        
        Args:
            split: 'train', 'val', or 'test'
            
        Returns:
            metrics: Dictionary with per-station and aggregate metrics
        """
        station_metrics = {}
        all_predictions = []
        all_targets = []
        
        for station_id in self.station_ids:
            X = self.station_data[station_id][f'X_{split}']
            y = self.station_data[station_id][f'y_{split}']
            
            model = self.models[station_id]
            y_pred = model.predict(X)
            
            # Compute metrics
            mse = np.mean((y - y_pred) ** 2)
            mae = np.mean(np.abs(y - y_pred))
            rmse = np.sqrt(mse)
            
            # R2 score
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
            
            station_metrics[station_id] = {
                'mse': mse,
                'mae': mae,
                'rmse': rmse,
                'r2': r2,
                'predictions': y_pred,
                'targets': y
            }
            
            all_predictions.extend(y_pred)
            all_targets.extend(y)
        
        # Aggregate metrics
        all_predictions = np.array(all_predictions)
        all_targets = np.array(all_targets)
        
        agg_mse = np.mean((all_targets - all_predictions) ** 2)
        agg_mae = np.mean(np.abs(all_targets - all_predictions))
        agg_rmse = np.sqrt(agg_mse)
        
        ss_res = np.sum((all_targets - all_predictions) ** 2)
        ss_tot = np.sum((all_targets - np.mean(all_targets)) ** 2)
        agg_r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
        
        return {
            'station_metrics': station_metrics,
            'aggregate': {
                'mse': agg_mse,
                'mae': agg_mae,
                'rmse': agg_rmse,
                'r2': agg_r2
            }
        }
