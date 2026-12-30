"""Black-Litterman posterior returns from market priors and investor views.

All inputs use a consistent annual frequency. Covariance matrices are expressed
in annual return units (e.g. 0.04 means 4% variance, not daily variance).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def posterior_returns(
    covariance: pd.DataFrame,
    market_weights: pd.Series,
    pick_matrix: pd.DataFrame,
    views: pd.Series,
    view_covariance: pd.DataFrame,
    tau: float = 0.05,
    risk_aversion: float = 2.5,
) -> dict[str, pd.Series | pd.DataFrame]:
    """Compute equilibrium priors and Black-Litterman posterior moments.

    Parameters
    ----------
    covariance:
        Positive-definite annual covariance matrix, indexed by asset names.
    market_weights:
        Market-cap or strategic equilibrium weights, indexed by assets.
    pick_matrix:
        K x N matrix P. Each row describes a relative or absolute view.
    views:
        K-vector Q containing the expected returns stated by the views.
    view_covariance:
        K x K uncertainty matrix Omega for the views.
    tau:
        Scalar uncertainty multiplier for the prior mean; must be positive.
    risk_aversion:
        Positive market risk-aversion coefficient used in pi = lambda * Sigma * w.

    Returns
    -------
    dict
        ``prior_returns``, ``posterior_returns`` and ``posterior_covariance``.
        The posterior covariance is the conditional covariance of the expected
        return estimate, not the full predictive covariance of realized returns.
    """
    if not isinstance(covariance, pd.DataFrame) or covariance.empty:
        raise ValueError("covariance must be a non-empty DataFrame")
    assets = list(covariance.index)
    if covariance.columns.tolist() != assets:
        raise ValueError("covariance must have matching row and column labels")
    if not isinstance(market_weights, pd.Series) or set(market_weights.index) != set(assets):
        raise ValueError("market_weights must be a Series indexed by all assets")
    if not isinstance(pick_matrix, pd.DataFrame) or pick_matrix.columns.tolist() != assets:
        raise ValueError("pick_matrix columns must match covariance asset order")
    if not isinstance(views, pd.Series) or views.index.tolist() != pick_matrix.index.tolist():
        raise ValueError("views must be indexed in the same order as pick_matrix rows")
    k = len(views)
    if k < 1:
        raise ValueError("at least one investor view is required")
    if not isinstance(view_covariance, pd.DataFrame):
        raise ValueError("view_covariance must be a DataFrame")
    if view_covariance.shape != (k, k):
        raise ValueError("view_covariance must be K x K")
    if (view_covariance.index.tolist() != views.index.tolist()
            or view_covariance.columns.tolist() != views.index.tolist()):
        raise ValueError("view_covariance labels must match the views index")
    if not np.isfinite(tau) or tau <= 0 or not np.isfinite(risk_aversion) or risk_aversion <= 0:
        raise ValueError("tau and risk_aversion must be finite and positive")

    sigma = covariance.to_numpy(dtype=float)
    weights = market_weights.reindex(assets).to_numpy(dtype=float)
    p = pick_matrix.to_numpy(dtype=float)
    q = views.to_numpy(dtype=float)
    omega = view_covariance.to_numpy(dtype=float)
    if not all(np.isfinite(x).all() for x in (sigma, weights, p, q, omega)):
        raise ValueError("all inputs must be finite")
    if not np.allclose(sigma, sigma.T, atol=1e-10):
        raise ValueError("covariance must be symmetric")
    if np.linalg.eigvalsh(sigma).min() <= 0:
        raise ValueError("covariance must be positive definite")
    if not np.isclose(weights.sum(), 1.0, atol=1e-6) or (weights < 0).any():
        raise ValueError("market_weights must be non-negative and sum to one")
    if not np.allclose(omega, omega.T, atol=1e-10) or np.linalg.eigvalsh(omega).min() <= 0:
        raise ValueError("view_covariance must be symmetric and positive definite")

    prior = risk_aversion * sigma @ weights
    tau_sigma = tau * sigma
    middle = p @ tau_sigma @ p.T + omega
    adjustment = tau_sigma @ p.T @ np.linalg.solve(middle, q - p @ prior)
    posterior = prior + adjustment
    posterior_cov = tau_sigma - tau_sigma @ p.T @ np.linalg.solve(middle, p @ tau_sigma)
    posterior_cov = (posterior_cov + posterior_cov.T) / 2
    return {
        "prior_returns": pd.Series(prior, index=assets, name="prior_return"),
        "posterior_returns": pd.Series(posterior, index=assets, name="posterior_return"),
        "posterior_covariance": pd.DataFrame(posterior_cov, index=assets, columns=assets),
    }
