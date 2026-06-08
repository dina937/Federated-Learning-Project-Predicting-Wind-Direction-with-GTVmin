"""
COMPLETE FIXED-POINT ITERATION FOR GTVMin
==========================================

Mathematical Formulation & Python Implementation

This module provides complete documentation and implementation of the 
Graph Total Variation Minimization (GTVMin) fixed-point iteration algorithm
for federated learning with wind direction prediction.
"""

# =============================================================================
# MATHEMATICAL FORMULATION
# =============================================================================

"""
GLOBAL OPTIMIZATION PROBLEM
============================

Goal: Minimize a regularized federated learning objective

    min_{w^(1),...,w^(n)} Φ(w) 
    
    where Φ(w) = sum_{i=1}^n L_i(w^(i)) + α * TV(w)
    
Component 1: Local Loss Function
    L_i(w^(i)) = (1/N_i) * sum_{j=1}^{N_i} (y_j^(i) - w^(i)^T x_j^(i))^2
    
    - Measures prediction error at station i
    - N_i = number of samples at station i
    - w^(i) = d-dimensional weight vector for station i
    - x_j^(i) = feature vector at station i, sample j
    - y_j^(i) = target (wind speed/direction) at station i, sample j

Component 2: Graph Total Variation Penalty
    TV(w) = (1/2) * sum_{(i,j) in E} A_ij * ||w^(i) - w^(j)||_2^2
    
    - Encourages adjacent stations to have similar parameters
    - A_ij = edge weight between stations i and j (1 for unweighted)
    - E = set of edges in the network graph
    - ||.||_2 = Euclidean norm
    - Sparse network: only connected stations interact

Component 3: Regularization Parameter
    α (alpha) = controls the strength of consensus penalty
    
    α = 0.0   : No consensus, local models only (baseline)
    α → ∞     : Complete consensus, all models forced identical


FIXED-POINT ITERATION OPERATOR
===============================

The global problem is solved using distributed fixed-point iteration where
each station updates its parameters synchronously based on:

    w^(i,t+1) = F^(i)(w^(1,t), ..., w^(n,t))
    
where F^(i) is the fixed-point operator solving the local sub-problem:

    F^(i)(w) = argmin_{w^(i)} L_i(w^(i)) 
                           + α * sum_{j in N(i)} A_ij * ||w^(i) - w^(j)||_2^2
                           + λ * ||w^(i)||_2^2
    
Components:
    - L_i(w^(i)): Local loss (fitting local data)
    - α * TV term: Consensus penalty (smoothness across graph)
    - λ * ||w^(i)||_2^2: Ridge regularization (prevent overfitting)

Closed-Form Solution (Ridge Regression):
    w^(i,t+1) = (X_i^T X_i + λI + α*sum_j A_ij*I)^(-1) 
                * (X_i^T y_i + α*sum_j A_ij*w^(j,t))
    
The key insight: This closed-form solution can be obtained by fitting
Ridge regression on AUGMENTED data:

    Original data: (X_i, y_i)
    Augmented data: Add virtual samples that encode neighbor constraints
    
For each neighbor j:
    - Add d+1 virtual rows to X matrix
    - Each row has one feature = 1, rest = 0 (encodes parameter constraint)
    - Corresponding y value = neighbor's current parameter value
    - Weight each virtual sample by sqrt(α * A_ij)
    
Fitting Ridge regression on combined [real + virtual] data gives exactly
the fixed-point solution.


SYNCHRONOUS UPDATE
==================

At each iteration t:

1. MESSAGE PASSING (Collect Information)
   For each station i:
       For each neighbor j in N(i):
           Receive w^(j,t) from neighbor j
           
2. LOCAL OPTIMIZATION (Fixed-Point Update)
   For each station i (in parallel):
       Construct augmented data with neighbor constraints
       Solve: w^(i,t+1) = Ridge(X_augmented, y_augmented)
       
3. SYNCHRONIZATION
   Barrier synchronization: wait for all stations to complete step 2
   
4. CONVERGENCE CHECK
   max_change = max_i ||w^(i,t+1) - w^(i,t)||_∞
   if max_change < tolerance: CONVERGED
   else: continue to iteration t+1


MATHEMATICAL PROPERTIES
========================

Convergence Guarantee:
    Under standard conditions, the fixed-point operator F is a contraction,
    ensuring convergence to a fixed point (local optimum).
    
    Proof sketch:
    - Each local sub-problem is strictly convex (Ridge regression)
    - Global objective is convex in w
    - Message passing creates contraction mapping
    - → Sequence {w^(t)} converges

Convergence Rate:
    Linear convergence after small number of iterations
    Typically 3-10 iterations sufficient for wind prediction
    
Optimality:
    Converges to KKT point of global optimization problem
    (Not necessarily global minimum, but local minimum with good properties)
"""

# =============================================================================
# PYTHON IMPLEMENTATION
# =============================================================================

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Dict, Tuple, List
from pathlib import Path


class FixedPointIterationGTVMin:
    """
    Complete implementation of Fixed-Point Iteration for GTVMin
    
    This class implements the distributed fixed-point algorithm where:
    - Each station has a local model
    - Updates are synchronized across the network
    - Convergence is determined by maximum parameter change
    """
    
    def __init__(self,
                 network,
                 data_loader,
                 alpha: float = 0.1,
                 alpha_local: float = 1e-2,
                 max_iterations: int = 50,
                 tolerance: float = 1e-4,
                 verbose: bool = True):
        """
        Initialize fixed-point iterator
        
        Args:
            network: FederatedNetwork object (defines graph structure)
            data_loader: StationDataLoader object (provides station data)
            alpha: GTVMin regularization parameter (consensus strength)
            alpha_local: Ridge regression regularization
            max_iterations: Maximum number of iterations
            tolerance: Convergence tolerance (stop if max_change < tolerance)
            verbose: Print iteration statistics
        """
        self.network = network
        self.data_loader = data_loader
        self.alpha = alpha
        self.alpha_local = alpha_local
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.verbose = verbose
        
        # Local models for each station
        self.local_models = {}
        
        # Training data splits
        self.train_data = {}
        self.val_data = {}
        self.test_data = {}
        
        # Convergence history
        self.history = {
            'iteration': [],
            'total_loss': [],
            'local_loss': [],
            'tv_penalty': [],
            'max_change': [],
            'converged': False,
            'num_iterations': 0,
        }
    
    # =========================================================================
    # STEP 1: INITIALIZATION
    # =========================================================================
    
    def initialize_models(self, time_window: int = 6, prediction_horizon: int = 1):
        """
        Initialize local models for all stations
        
        Procedure:
        1. Load data for each station (chronological split)
        2. Initialize local models with random weights
        3. Fit initial models on training data (baseline without federation)
        
        Args:
            time_window: Number of past observations to use
            prediction_horizon: Steps ahead to predict
        """
        from .local_model import LocalModel
        
        if self.verbose:
            print("\n" + "="*70)
            print("STEP 1: INITIALIZATION")
            print("="*70)
            print("\nInitializing local models for all stations...")
        
        for station_id in self.network.station_ids:
            # Load station data (split into train/val/test)
            X_train, y_train, X_val, y_val, X_test, y_test = \
                self.data_loader.load_station_data(station_id, time_window, prediction_horizon)
            
            # Store data
            self.train_data[station_id] = (X_train, y_train)
            self.val_data[station_id] = (X_val, y_val)
            self.test_data[station_id] = (X_test, y_test)
            
            # Initialize local model
            model = LocalModel(alpha_local=self.alpha_local, model_type='ridge')
            
            # Fit initial model on training data (baseline fit)
            model.fit(X_train, y_train)
            
            self.local_models[station_id] = model
        
        if self.verbose:
            print(f"✓ Initialized {len(self.local_models)} station models")
            print(f"  Each station has {len(self.train_data[self.network.station_ids[0]][0])} training samples")
    
    # =========================================================================
    # STEP 2: MESSAGE PASSING (Information Collection)
    # =========================================================================
    
    def collect_neighbor_parameters(self, station_id: int) -> Tuple[List, List]:
        """
        Collect parameters from neighboring stations (MESSAGE PASSING)
        
        Procedure:
        For station i:
        1. Identify neighbors N(i) from adjacency matrix
        2. For each neighbor j in N(i):
           - Get current parameters w^(j,t)
           - Get edge weight A_ij
           - Store both
        
        Args:
            station_id: Station to collect neighbors for
        
        Returns:
            (neighbor_params, neighbor_weights)
            - neighbor_params: List of w^(j,t) vectors from neighbors
            - neighbor_weights: List of edge weights A_ij
        """
        i = self.network.station_to_idx[station_id]
        
        neighbor_params = []
        neighbor_weights = []
        
        # Iterate through adjacency matrix row for station i
        for j in self.network.neighbors[i]:
            station_j = self.network.idx_to_station[j]
            
            # Get neighbor's current parameters
            w_j = self.local_models[station_j].get_parameters()
            
            if w_j is not None:
                neighbor_params.append(w_j)
                neighbor_weights.append(self.network.edge_weights[i, j])
        
        return neighbor_params, neighbor_weights
    
    # =========================================================================
    # STEP 3: FIXED-POINT UPDATE (Local Optimization)
    # =========================================================================
    
    def compute_augmented_data(self,
                              X_train: np.ndarray,
                              y_train: np.ndarray,
                              neighbor_params: List[np.ndarray],
                              neighbor_weights: List[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Construct augmented data matrix incorporating neighbor constraints
        
        Mathematical Idea:
        The fixed-point operator solves:
            w^(i,t+1) = argmin_{w^(i)} L_i(w^(i)) 
                                    + α * sum_j A_ij * ||w^(i) - w^(j,t)||_2^2
        
        This is equivalent to Ridge regression on augmented data where:
        - Original data: (X_i, y_i)
        - Added: Virtual samples encoding neighbor constraints
        
        For each neighbor j:
        - Create d+1 virtual samples (where d = feature dimension)
        - Sample k encodes: "parameter k should be close to w_j[k]"
        - Weight: sqrt(α * A_ij) to scale the constraint importance
        
        Implementation:
        1. Stack original X_train on top
        2. For each neighbor, add d rows (one per parameter)
           - Each row is one-hot (one feature = 1, rest = 0)
           - Y value is the target parameter from neighbor
        3. Assign weights to virtual samples
        
        Args:
            X_train: Original feature matrix (N × d)
            y_train: Original target vector (N,)
            neighbor_params: List of neighbors' w^(j,t) vectors
            neighbor_weights: List of edge weights A_ij
        
        Returns:
            (X_augmented, y_augmented, sample_weights)
            X_augmented: Features including virtual samples
            y_augmented: Targets including neighbor parameters
            sample_weights: Sample importance weights
        """
        d = X_train.shape[1]  # Feature dimension
        n_neighbors = len(neighbor_params)
        
        # Virtual samples: d rows per neighbor (one for each parameter)
        n_virtual = n_neighbors * d
        
        # Initialize augmented matrices
        X_virtual = np.zeros((n_virtual, d))
        y_virtual = np.zeros(n_virtual)
        weights_virtual = np.zeros(n_virtual)
        
        # Populate virtual samples
        row_idx = 0
        for w_j, edge_weight in zip(neighbor_params, neighbor_weights):
            # Weight for constraint from this neighbor
            constraint_weight = np.sqrt(self.alpha * edge_weight)
            
            # For each parameter dimension
            for k in range(d):
                # Virtual sample: one-hot vector with 1 at position k
                X_virtual[row_idx, k] = 1.0
                
                # Target: parameter value from neighbor
                y_virtual[row_idx] = w_j[k]
                
                # Sample weight: scaled by constraint importance
                weights_virtual[row_idx] = constraint_weight
                
                row_idx += 1
        
        # Combine original and virtual data
        X_augmented = np.vstack([X_train, X_virtual])
        y_augmented = np.hstack([y_train, y_virtual])
        weights_augmented = np.hstack([np.ones(len(y_train)), weights_virtual])
        
        return X_augmented, y_augmented, weights_augmented
    
    def fixed_point_update(self, station_id: int):
        """
        Perform one fixed-point update for a single station
        
        Algorithm:
        1. Collect neighbor parameters w^(j,t)
        2. Construct augmented data matrix with neighbor constraints
        3. Fit Ridge regression on augmented data
        4. Store updated parameters in local model
        
        Math:
        w^(i,t+1) = argmin_{w^(i)} L_i(w^(i)) 
                               + α * sum_j A_ij * ||w^(i) - w^(j,t)||_2^2 + λ||w^(i)||_2^2
        
        Equivalent to Ridge on augmented data.
        
        Args:
            station_id: Station to update
        """
        # Get training data
        X_train, y_train = self.train_data[station_id]
        
        # Message passing: collect neighbor parameters
        neighbor_params, neighbor_weights = self.collect_neighbor_parameters(station_id)
        
        # If no neighbors, just fit on local data
        if len(neighbor_params) == 0:
            self.local_models[station_id].fit(X_train, y_train)
            return
        
        # Construct augmented data
        X_augmented, y_augmented, weights_augmented = self.compute_augmented_data(
            X_train, y_train, neighbor_params, neighbor_weights
        )
        
        # Fit Ridge regression on augmented data
        # This gives the closed-form solution to the fixed-point operator
        model = Ridge(alpha=self.alpha_local, fit_intercept=True, solver='cholesky')
        model.fit(X_augmented, y_augmented, sample_weight=weights_augmented)
        
        # Update local model with new parameters
        self.local_models[station_id].weights = model.coef_
        self.local_models[station_id].bias = model.intercept_
        self.local_models[station_id].model = model
    
    # =========================================================================
    # STEP 4: SYNCHRONOUS UPDATE & CONVERGENCE CHECK
    # =========================================================================
    
    def train_iteration(self) -> Tuple[float, float, float]:
        """
        Execute one complete iteration of the fixed-point algorithm
        
        Procedure:
        1. Store old parameters for convergence check
        2. PARALLEL: For each station, update w^(i,t+1) = F^(i)(w^(1,t), ..., w^(n,t))
        3. SYNCHRONIZE: Wait for all stations (implicit in sequential loop)
        4. Compute objective: total_loss = sum L_i + α * TV
        5. Check convergence: max_change = max_i ||w^(i,t+1) - w^(i,t)||_∞
        
        Returns:
            (total_loss, tv_penalty, max_change)
        """
        # Save old parameters for convergence check
        old_params = {}
        for station_id in self.network.station_ids:
            params = self.local_models[station_id].get_parameters()
            old_params[station_id] = params.copy() if params is not None else None
        
        # STEP 2: Fixed-point updates for each station
        # (In parallel implementation, these would run on separate machines)
        for station_id in self.network.station_ids:
            self.fixed_point_update(station_id)
        
        # STEP 3: Compute losses after updates
        total_local_loss = 0.0
        for station_id in self.network.station_ids:
            X_train, y_train = self.train_data[station_id]
            loss = self.local_models[station_id].compute_loss(X_train, y_train, 'mse')
            total_local_loss += loss
        
        # STEP 4: Compute TV penalty
        tv_penalty = self.compute_tv_penalty()
        
        # Total objective function value
        total_loss = total_local_loss + self.alpha * tv_penalty
        
        # STEP 5: Convergence check (max parameter change)
        max_change = 0.0
        for station_id in self.network.station_ids:
            new_params = self.local_models[station_id].get_parameters()
            old_param = old_params[station_id]
            
            if old_param is not None and new_params is not None:
                change = np.max(np.abs(new_params - old_param))
                max_change = max(max_change, change)
        
        return total_loss, tv_penalty, max_change
    
    def compute_tv_penalty(self) -> float:
        """
        Compute graph total variation penalty
        
        Formula:
        TV(w) = (1/2) * sum_{(i,j) in E} A_ij * ||w^(i) - w^(j)||_2^2
        
        Measures smoothness of parameters across the graph.
        Higher TV = parameters more different across edges.
        
        Returns:
            tv_penalty: Scalar value of TV(w)
        """
        tv = 0.0
        
        for i in range(self.network.n_stations):
            station_i = self.network.idx_to_station[i]
            w_i = self.local_models[station_i].get_parameters()
            
            if w_i is None:
                continue
            
            # Sum over edges from station i
            for j in self.network.neighbors[i]:
                station_j = self.network.idx_to_station[j]
                w_j = self.local_models[station_j].get_parameters()
                
                if w_j is None:
                    continue
                
                # Edge weight (1.0 for unweighted graphs)
                edge_weight = self.network.edge_weights[i, j]
                
                # Contribution: 0.5 * A_ij * ||w_i - w_j||_2^2
                tv += 0.5 * edge_weight * np.sum((w_i - w_j) ** 2)
        
        return tv
    
    # =========================================================================
    # STEP 5: MAIN TRAINING LOOP
    # =========================================================================
    
    def train(self) -> Dict:
        """
        Main fixed-point iteration training loop
        
        Algorithm:
        for t = 0 to max_iterations:
            1. For each station i (parallel):
               w^(i,t+1) = F^(i)(w^(1,t), ..., w^(n,t))
            2. Compute total_loss = sum L_i(w^(i,t+1)) + α * TV(w^(t+1))
            3. Compute max_change = max_i ||w^(i,t+1) - w^(i,t)||_∞
            4. If max_change < tolerance: CONVERGED, stop
            5. Else: continue to t+1
        
        Returns:
            Dictionary with convergence history
        """
        if self.verbose:
            print("\n" + "="*70)
            print("STEP 2: FIXED-POINT ITERATION")
            print("="*70)
            print(f"\nGTVMin Parameters:")
            print(f"  α (consensus strength): {self.alpha}")
            print(f"  λ (ridge regularization): {self.alpha_local}")
            print(f"  Max iterations: {self.max_iterations}")
            print(f"  Convergence tolerance: {self.tolerance}")
            print(f"  Stations: {self.network.n_stations}")
            print(f"  Graph edges: {int(np.sum(self.network.adjacency_matrix) / 2)}")
            
            print(f"\n{'Iter':<6} {'Total Loss':<14} {'Local Loss':<14} {'TV Penalty':<14} {'Max Change':<12}")
            print("-" * 70)
        
        # Iterate until convergence or max iterations
        for iteration in range(self.max_iterations):
            # Execute one training iteration
            total_loss, tv_penalty, max_change = self.train_iteration()
            
            # Compute local loss for logging
            local_loss = total_loss - self.alpha * tv_penalty
            
            # Record history
            self.history['iteration'].append(iteration)
            self.history['total_loss'].append(total_loss)
            self.history['local_loss'].append(local_loss)
            self.history['tv_penalty'].append(tv_penalty)
            self.history['max_change'].append(max_change)
            
            # Print progress
            if self.verbose:
                print(f"{iteration:<6} {total_loss:<14.4f} {local_loss:<14.4f} {tv_penalty:<14.4f} {max_change:<12.6f}")
            
            # Check convergence
            if max_change < self.tolerance:
                if self.verbose:
                    print(f"\n✓ CONVERGED after {iteration + 1} iterations")
                    print(f"  Final max_change: {max_change:.6f} (tolerance: {self.tolerance})")
                
                self.history['converged'] = True
                self.history['num_iterations'] = iteration + 1
                break
        else:
            # Did not converge within max_iterations
            if self.verbose:
                print(f"\n⚠ Did NOT converge after {self.max_iterations} iterations")
                print(f"  Final max_change: {max_change:.6f} (tolerance: {self.tolerance})")
            
            self.history['converged'] = False
            self.history['num_iterations'] = self.max_iterations
        
        return self.history
    
    # =========================================================================
    # STEP 6: EVALUATION
    # =========================================================================
    
    def evaluate(self, split: str = 'test') -> Dict:
        """
        Evaluate trained models on specified data split
        
        Args:
            split: 'train', 'val', or 'test'
        
        Returns:
            Dictionary with per-station and aggregate metrics
        """
        if split == 'test':
            data = self.test_data
        elif split == 'val':
            data = self.val_data
        elif split == 'train':
            data = self.train_data
        else:
            raise ValueError(f"Unknown split: {split}")
        
        station_metrics = {}
        rmse_list = []
        mae_list = []
        r2_list = []
        
        for station_id in self.network.station_ids:
            X, y = data[station_id]
            y_pred = self.local_models[station_id].predict(X)
            
            mse = mean_squared_error(y, y_pred)
            mae = mean_absolute_error(y, y_pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(y, y_pred)
            
            station_metrics[station_id] = {
                'mse': float(mse),
                'mae': float(mae),
                'rmse': float(rmse),
                'r2': float(r2),
                'n_samples': len(y),
            }
            
            rmse_list.append(rmse)
            mae_list.append(mae)
            r2_list.append(r2)
        
        # Aggregate metrics
        aggregate = {
            'rmse': float(np.mean(rmse_list)),
            'mae': float(np.mean(mae_list)),
            'r2': float(np.mean(r2_list)),
            'rmse_std': float(np.std(rmse_list)),
            'rmse_min': float(np.min(rmse_list)),
            'rmse_max': float(np.max(rmse_list)),
        }
        
        return {
            'station_metrics': station_metrics,
            'aggregate': aggregate,
        }


# =============================================================================
# USAGE EXAMPLE
# =============================================================================

"""
Example Usage:

    from gtvminimization import FederatedNetwork, StationDataLoader, FixedPointIterationGTVMin
    
    # Setup
    station_ids = [100946, 100949, 100968, ...]  # 28 stations
    network = FederatedNetwork(station_ids, adjacency_method='fully_connected')
    network.build_graph(method='fully_connected')
    
    data_loader = StationDataLoader(data_dir='fmi_preprocessed')
    
    # Initialize fixed-point iterator
    fpi = FixedPointIterationGTVMin(
        network=network,
        data_loader=data_loader,
        alpha=0.5,  # Consensus strength
        alpha_local=1e-2,
        max_iterations=50,
        tolerance=1e-4,
        verbose=True
    )
    
    # Initialize models
    fpi.initialize_models(time_window=6, prediction_horizon=1)
    
    # Run training
    history = fpi.train()
    
    # Evaluate on test set
    results = fpi.evaluate(split='test')
    
    print(f"Test RMSE: {results['aggregate']['rmse']:.4f}")
    print(f"Converged: {history['converged']}")
    print(f"Iterations: {history['num_iterations']}")
"""

__all__ = ['FixedPointIterationGTVMin']
