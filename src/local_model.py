"""
local_model.py
--------------
Local hypothesis classes used by the GTVMin federated pipeline.

Two estimators:
    * LocalOnlyModel        -- baseline; ridge regression on local data only.
    * LocalFederatedModel   -- one step of the fixed-point operator F^(i):
                               ridge regression on the local data AUGMENTED
                               with one virtual sample per neighbour, whose
                               target is the neighbour's current parameter.

Both wrap sklearn.linear_model.Ridge so that

    .fit(...) -> closed-form solution of the per-node sub-problem,
    .predict(X) -> X @ coef_  +  intercept_.

Math reference (matches the report):

    Local sub-problem solved by LocalFederatedModel:

        w_i^new = argmin_w  || X_i w - y_i ||^2
                          + alpha * sum_{j in N(i)} A_ij || w - w_j ||^2
                          + lambda || w ||^2.

    Augmented-data trick:  stack sqrt(alpha*A_ij)*I_d and target w_j
    underneath the local block; calling Ridge(alpha=lambda).fit on the
    stacked system gives exactly the closed-form solution above.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from sklearn.linear_model import Ridge


# Default ridge strength (lambda in the report). Kept small so the
# regulariser does not dominate the GTV term unless the user wants it to.
DEFAULT_RIDGE_LAMBDA = 1e-2


class LocalOnlyModel:
    """
    Baseline: ridge regression trained on a single station's data,
    with NO communication with neighbours. Used as the alpha = 0
    point of comparison in the experiments.
    """

    def __init__(
        self,
        station_id: int,
        feature_dim: int,
        ridge_lambda: float = DEFAULT_RIDGE_LAMBDA,
    ) -> None:
        self.station_id = station_id
        self.feature_dim = int(feature_dim)
        self.ridge_lambda = float(ridge_lambda)

        # Filled in by .fit()
        self.coef_: np.ndarray = np.zeros(self.feature_dim, dtype=float)
        self.intercept_: float = 0.0
        self._fitted: bool = False

    # ------------------------------------------------------------------
    # Fit / predict
    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray) -> "LocalOnlyModel":
        """Closed-form ridge regression on (X, y)."""
        if X.ndim != 2:
            raise ValueError(f"Expected 2D X, got shape {X.shape}")
        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"X has {X.shape[0]} rows but y has {y.shape[0]}"
            )

        model = Ridge(alpha=self.ridge_lambda, fit_intercept=True)
        model.fit(X, y)
        self.coef_ = np.asarray(model.coef_, dtype=float).ravel()
        self.intercept_ = float(model.intercept_)
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Linear prediction y_hat = X @ coef_ + intercept_."""
        return X @ self.coef_ + self.intercept_

    def compute_loss(self, X: np.ndarray, y: np.ndarray) -> float:
        """Mean squared error on (X, y)."""
        if X.shape[0] == 0:
            return float("nan")
        residual = self.predict(X) - y
        return float(np.mean(residual ** 2))


class LocalFederatedModel:
    """
    One step of the GTVMin fixed-point operator F^(i).

    A call to .fit(X_local, y_local, neighbor_weights, neighbor_params)
    solves the augmented ridge problem and stores the resulting parameter
    vector in ``self.coef_``. .get_params() returns the same vector so
    the fixed-point iterator can broadcast it to neighbours.

    Attributes
    ----------
    station_id : int
    feature_dim : int
    alpha : float
        GTVMin regularisation strength (penalty on || w_i - w_j ||^2).
    ridge_lambda : float
        Background ridge regularisation; small by default.
    coef_ : np.ndarray, shape (feature_dim,)
    intercept_ : float
    """

    def __init__(
        self,
        station_id: int,
        feature_dim: int,
        alpha: float,
        ridge_lambda: float = DEFAULT_RIDGE_LAMBDA,
    ) -> None:
        self.station_id = station_id
        self.feature_dim = int(feature_dim)
        self.alpha = float(alpha)
        self.ridge_lambda = float(ridge_lambda)

        self.coef_: np.ndarray = np.zeros(self.feature_dim, dtype=float)
        self.intercept_: float = 0.0
        self._fitted: bool = False

    # ------------------------------------------------------------------
    # Augmented-data construction
    # ------------------------------------------------------------------
    def _augment(
        self,
        X_local: np.ndarray,
        y_local: np.ndarray,
        neighbor_weights: Dict[int, float],
        neighbor_params: Dict[int, np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Stack the local block on top of one virtual sample per neighbour.

        Local block: X_local, y_local  (m x d, m).
        Virtual block per neighbour j:
            features = sqrt(alpha * A_ij) * I_d   (d x d)
            target   = sqrt(alpha * A_ij) * w_j   (d,)
        """
        d = self.feature_dim
        X_blocks = [X_local]
        y_blocks = [y_local]

        # When alpha == 0 there is no neighbour coupling -> identical to
        # LocalOnlyModel (this gives us the alpha-sweep limit for free).
        if self.alpha > 0.0:
            for nb_id, A_ij in neighbor_weights.items():
                if nb_id not in neighbor_params:
                    continue
                s = float(np.sqrt(max(self.alpha * A_ij, 0.0)))
                if s == 0.0:
                    continue
                X_blocks.append(s * np.eye(d, dtype=float))
                y_blocks.append(s * np.asarray(neighbor_params[nb_id],
                                               dtype=float).ravel())

        X_aug = np.vstack(X_blocks)
        y_aug = np.concatenate(y_blocks)
        return X_aug, y_aug

    # ------------------------------------------------------------------
    # Fit / predict
    # ------------------------------------------------------------------
    def fit(
        self,
        X_local: np.ndarray,
        y_local: np.ndarray,
        neighbor_weights: Optional[Dict[int, float]] = None,
        neighbor_params: Optional[Dict[int, np.ndarray]] = None,
    ) -> "LocalFederatedModel":
        """
        Solve the augmented ridge problem and store the result.

        Parameters
        ----------
        X_local, y_local
            Local training data of this station.
        neighbor_weights
            Mapping {neighbor_id: A_ij}. Pass {} (or None) for no
            neighbours -> reduces to plain local ridge.
        neighbor_params
            Mapping {neighbor_id: w_j}. Must contain all ids referenced
            by neighbor_weights when alpha > 0.
        """
        if X_local.ndim != 2:
            raise ValueError(f"Expected 2D X_local, got {X_local.shape}")
        if X_local.shape[1] != self.feature_dim:
            raise ValueError(
                f"Feature dim mismatch: model expects "
                f"{self.feature_dim}, X has {X_local.shape[1]}"
            )

        neighbor_weights = neighbor_weights or {}
        neighbor_params = neighbor_params or {}

        X_aug, y_aug = self._augment(
            X_local, y_local, neighbor_weights, neighbor_params,
        )

        # We fit with intercept on the augmented system. The virtual
        # rows have y = sqrt(alpha*A_ij) * w_j and feature rows that
        # do NOT include the all-ones intercept column, so sklearn's
        # `fit_intercept` only affects the local block (it centres on
        # the augmented mean, which is dominated by the m local rows).
        model = Ridge(alpha=self.ridge_lambda, fit_intercept=True)
        model.fit(X_aug, y_aug)

        self.coef_ = np.asarray(model.coef_, dtype=float).ravel()
        self.intercept_ = float(model.intercept_)
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Linear prediction y_hat = X @ coef_ + intercept_."""
        return X @ self.coef_ + self.intercept_

    def get_params(self) -> np.ndarray:
        """Return the current weight vector (for broadcast to neighbours)."""
        return self.coef_.copy()

    def compute_loss(self, X: np.ndarray, y: np.ndarray) -> float:
        """Mean squared error on (X, y)."""
        if X.shape[0] == 0:
            return float("nan")
        residual = self.predict(X) - y
        return float(np.mean(residual ** 2))
