"""Long-only portfolio construction."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def _optimise(objective, n, constraints=()):
    result = minimize(objective, np.full(n, 1 / n), method="SLSQP", bounds=[(0, 1)] * n,
                      constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}, *constraints],
                      options={"ftol": 1e-12, "maxiter": 500})
    if not result.success:
        raise RuntimeError(f"optimisation failed: {result.message}")
    return result.x


def min_variance(cov):
    c = np.asarray(cov) * 252
    return _optimise(lambda w: w @ c @ w, len(c))


def max_sharpe(mean, cov, rf=0.0):
    """Tangency portfolio from daily moments. Very sensitive to the mean estimate."""
    m, c = np.asarray(mean) * 252, np.asarray(cov) * 252
    return _optimise(lambda w: -(w @ m - rf) / np.sqrt(w @ c @ w), len(m))


def risk_parity(cov):
    """Weights whose contributions to portfolio variance are equal."""
    c = np.asarray(cov) * 252
    n = len(c)

    def spread(w):
        contribution = w * (c @ w) / (w @ c @ w)
        return float(((contribution - 1 / n) ** 2).sum())

    return _optimise(spread, n)


def risk_contributions(weights, cov):
    w, c = np.asarray(weights), np.asarray(cov)
    return w * (c @ w) / (w @ c @ w)


def compare(return_frame, rf=0.0):
    """Weights of the standard constructions, estimated on the sample supplied."""
    mean, cov = return_frame.mean(), return_frame.cov()
    weights = {"equal": np.full(len(mean), 1 / len(mean)), "min_variance": min_variance(cov),
               "max_sharpe": max_sharpe(mean, cov, rf), "risk_parity": risk_parity(cov)}
    return pd.DataFrame(weights, index=return_frame.columns)
