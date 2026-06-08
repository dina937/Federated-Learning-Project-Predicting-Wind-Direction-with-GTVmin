"""
trainer.py
==========
High-level training API that wraps GTVMinFederatedLearning.

Provides:
- Unified interface for training different graph topologies
- Alpha tuning via validation RMSE
- Per-system results aggregation
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple
try:
    from gtvminimization import GTVMinFederatedLearning, FederatedNetwork, StationDataLoader, LocalModel
except ImportError:
    from .gtvminimization import GTVMinFederatedLearning, FederatedNetwork, StationDataLoader, LocalModel
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


class GTVMinTrainer:
    """
    Trainer for GTVMin federated learning with alpha tuning.
    
    Workflow:
        1. Initialize network (graph topology)
        2. Load data from all stations
        3. For each alpha value:
           a. Train on train set (fixed-point iterations)
           b. Evaluate on validation set
           c. Record validation metrics
        4. Select best alpha (lowest validation RMSE)
        5. Evaluate best model on test set
    """
    
    def __init__(self, 
                 station_ids: list,
                 graph_method: str = 'fully_connected',
                 knn_k: int = 3,
                 alpha_values: list = None,
                 alpha_local: float = 1e-2,
                 max_iterations: int = 50,
                 tolerance: float = 1e-4,
                 data_dir: str = 'src/fmi_preprocessed',
                 random_seed: int = 42):
        """
        Initialize GTVMin trainer.
        
        Args:
            station_ids: List of station IDs to include
            graph_method: 'fully_connected' or 'k_nearest'
            knn_k: k value for k-nearest neighbors
            alpha_values: List of alpha values to tune over
            alpha_local: Local ridge regularization
            max_iterations: Maximum fixed-point iterations
            tolerance: Convergence tolerance
            data_dir: Path to preprocessed data directory
            random_seed: Random seed for reproducibility
        """
        np.random.seed(random_seed)
        
        self.station_ids = station_ids
        self.graph_method = graph_method
        self.knn_k = knn_k
        self.alpha_values = alpha_values if alpha_values is not None else [0.0, 0.1, 0.5, 1.0, 10.0]
        self.alpha_local = alpha_local
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.data_dir = data_dir
        self.random_seed = random_seed
        
        # Initialize network and data loader
        self.network = FederatedNetwork(station_ids, adjacency_method=graph_method)
        self.data_loader = StationDataLoader(data_dir=data_dir)
        
        # Results storage
        self.results = {
            'alpha_tuning': {},  # alpha -> validation metrics
            'best_alpha': None,
            'test_results': None,
        }
    
    def train(self) -> Dict:
        """
        Run complete training pipeline:
        1. Build graph
        2. Tune alpha (find best alpha using validation RMSE)
        3. Train best model on full train set
        4. Evaluate on test set
        
        Returns:
            Dictionary with results
        """
        print(f"\n{'='*70}")
        print(f"  GTVMin Trainer")
        print(f"  Graph: {self.graph_method}" + (f" (k={self.knn_k})" if self.knn_k else ""))
        print(f"  Stations: {len(self.station_ids)}")
        print(f"  Alpha values to tune: {self.alpha_values}")
        print(f"{'='*70}")
        
        # Build graph
        self.network.build_graph(method=self.graph_method, k=self.knn_k if self.graph_method == 'k_nearest' else None)
        
        # Tune alpha
        print(f"\n[1/3] Alpha Tuning (Finding best alpha via validation RMSE)...")
        val_results = self._tune_alpha()
        
        # Extract best alpha
        best_alpha = min(val_results.keys(), key=lambda a: val_results[a]['rmse'])
        self.results['best_alpha'] = best_alpha
        
        print(f"      Best alpha: {best_alpha} (validation RMSE: {val_results[best_alpha]['rmse']:.4f})")
        
        # Train best model
        print(f"\n[2/3] Training best model on full training set...")
        gtvmin = GTVMinFederatedLearning(
            network=self.network,
            data_loader=self.data_loader,
            alpha=best_alpha,
            alpha_local=self.alpha_local,
            max_iterations=self.max_iterations,
            tolerance=self.tolerance
        )
        gtvmin.initialize_stations()
        gtvmin.train_federated(verbose=True)
        
        # Evaluate on test set
        print(f"\n[3/3] Evaluating on test set...")
        test_metrics = gtvmin.evaluate_all(split='test')
        self.results['test_results'] = test_metrics
        
        print(f"      Test RMSE: {test_metrics['aggregate']['rmse']:.4f}")
        print(f"      Test MAE:  {test_metrics['aggregate']['mae']:.4f}")
        print(f"      Test R²:   {test_metrics['aggregate']['r2']:.4f}")
        
        self.results['trainer'] = gtvmin  # Store for later use
        
        return self.results
    
    def _tune_alpha(self) -> Dict:
        """
        Tune alpha parameter using validation set.
        
        For each alpha value:
        1. Train GTVMin model with that alpha
        2. Evaluate on validation set
        3. Record validation metrics
        
        Returns:
            Dictionary: {alpha -> {'rmse': float, 'mae': float, 'r2': float}}
        """
        val_results = {}
        
        for alpha in self.alpha_values:
            print(f"\n  Alpha = {alpha}")
            
            # Create and train GTVMin
            gtvmin = GTVMinFederatedLearning(
                network=self.network,
                data_loader=self.data_loader,
                alpha=alpha,
                alpha_local=self.alpha_local,
                max_iterations=self.max_iterations,
                tolerance=self.tolerance
            )
            
            gtvmin.initialize_stations()
            gtvmin.train_federated(verbose=False)
            
            # Evaluate on validation set
            val_metrics = gtvmin.evaluate_all(split='val')
            
            val_results[alpha] = {
                'rmse': val_metrics['aggregate']['rmse'],
                'mae': val_metrics['aggregate']['mae'],
                'r2': val_metrics['aggregate']['r2'],
            }
            
            print(f"    Val RMSE: {val_results[alpha]['rmse']:.4f}, "
                  f"Val MAE: {val_results[alpha]['mae']:.4f}, "
                  f"Val R²: {val_results[alpha]['r2']:.4f}")
        
        self.results['alpha_tuning'] = val_results
        return val_results
    
    def get_station_predictions(self, split: str = 'test') -> Dict:
        """Get per-station predictions from best model"""
        if 'trainer' not in self.results:
            raise ValueError("Must call train() first")
        
        trainer = self.results['trainer']
        return trainer.get_all_predictions(split=split)
    
    def get_station_metrics(self, split: str = 'test') -> pd.DataFrame:
        """Get per-station metrics for best model"""
        if self.results['test_results'] is None:
            raise ValueError("Must call train() first")
        
        metrics_list = []
        for station_id, metrics in self.results['test_results']['station_metrics'].items():
            row = {
                'station_id': station_id,
                'rmse': metrics['rmse'],
                'mae': metrics['mae'],
                'r2': metrics['r2'],
                'n_samples': metrics['n_samples'],
            }
            metrics_list.append(row)
        
        return pd.DataFrame(metrics_list)


__all__ = ['GTVMinTrainer']
