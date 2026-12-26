"""Classical baseline: a random-forest regressor (scikit-learn) on the same features and splits."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from .utils import iter_grid


def fit_random_forest(X_train, y_train, seed: int, n_jobs: int = 1, **params) -> RandomForestRegressor:
    """Fit one random forest with the given hyper-parameters."""
    model = RandomForestRegressor(random_state=seed, n_jobs=n_jobs, **params)
    return model.fit(X_train, y_train)


def tune_random_forest(X_train, y_train, X_val, y_val, grid: dict, seed: int, n_jobs: int = 1):
    """Small grid search; the configuration with the lowest *validation* RMSE is selected.

    Returns ``(best_model, best_params)``. The test set is never touched here.
    """
    best_model, best_params, best_rmse = None, None, np.inf
    for params in iter_grid(grid):
        model = fit_random_forest(X_train, y_train, seed, n_jobs, **params)
        val_rmse = float(np.sqrt(np.mean((model.predict(X_val) - y_val) ** 2)))
        if val_rmse < best_rmse:
            best_model, best_params, best_rmse = model, params, val_rmse
    return best_model, best_params
