"""One-day Value at Risk and Expected Shortfall with out-of-sample backtests.

VaR is returned as a return threshold (a negative number). Every forecast for
day *t* uses information up to day *t-1* only.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2, norm

METHODS = ("historical", "parametric", "ewma", "garch")


def var_es(sample, level=0.99, method="historical"):
    """Point estimate from a sample of past returns: ``(VaR, ES)``."""
    x = np.asarray(sample, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 30 or not 0.5 < level < 1:
        raise ValueError("need at least 30 observations and 0.5 < level < 1")
    alpha = 1 - level
    if method == "historical":
        var = np.quantile(x, alpha)
        return float(var), float(x[x <= var].mean())
    if method == "parametric":
        mu, sd = x.mean(), x.std(ddof=1)
        z = norm.ppf(alpha)
        return float(mu + z * sd), float(mu - sd * norm.pdf(z) / alpha)
    raise ValueError("method must be historical or parametric")


def ewma_variance(x, lam=0.94):
    """RiskMetrics recursion; element *t* is the forecast made at *t-1*."""
    x = np.asarray(x, dtype=float)
    out = np.empty(x.size + 1)
    out[0] = x[:30].var()
    for t, value in enumerate(x):
        out[t + 1] = lam * out[t] + (1 - lam) * value**2
    return out


def _garch_path(params, x, initial):
    omega, alpha, beta = params
    h = np.empty(x.size + 1)
    h[0] = initial
    for t, value in enumerate(x):
        h[t + 1] = omega + alpha * value**2 + beta * h[t]
    return h


def fit_garch(sample):
    """Gaussian quasi-maximum likelihood GARCH(1,1) with zero mean.

    Returns ``(omega, alpha, beta)`` for the unscaled returns.
    """
    x = np.asarray(sample, dtype=float)
    scale = x.std()
    if x.size < 100 or scale == 0:
        raise ValueError("GARCH needs at least 100 non-constant observations")
    z = x / scale

    def nll(params):
        h = _garch_path(params, z, 1.0)[:-1]
        return 0.5 * np.sum(np.log(h) + z**2 / h)

    result = minimize(nll, [0.05, 0.08, 0.87], method="SLSQP",
                      bounds=[(1e-6, 1.0), (0.0, 1.0), (0.0, 0.999)],
                      constraints={"type": "ineq", "fun": lambda p: 0.999 - p[1] - p[2]})
    omega, alpha, beta = result.x
    return float(omega * scale**2), float(alpha), float(beta)


def rolling_var(return_series, level=0.99, method="historical", window=500, refit=20):
    """Walk-forward VaR series aligned with the day being forecast."""
    r = pd.Series(return_series).dropna()
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if len(r) <= window:
        raise ValueError("series must be longer than the estimation window")
    x = r.to_numpy()
    z = norm.ppf(1 - level)
    out = np.full(x.size, np.nan)
    if method == "ewma":
        out[window:] = z * np.sqrt(ewma_variance(x)[window:-1])
    else:
        params = None
        for i, t in enumerate(range(window, x.size)):
            past = x[t - window:t]
            if method == "garch":
                if i % refit == 0:
                    params = fit_garch(past)
                out[t] = z * np.sqrt(_garch_path(params, past, past.var())[-1])
            else:
                out[t] = var_es(past, level, method)[0]
    return pd.Series(out, index=r.index, name=method)


def _log_lik(successes, trials, p):
    """Bernoulli log-likelihood with the convention 0 * log 0 = 0."""
    total = 0.0
    if successes:
        total += successes * np.log(p)
    if trials - successes:
        total += (trials - successes) * np.log(1 - p)
    return total


def backtest(return_series, var_series, level=0.99):
    """Kupiec coverage, Christoffersen independence and conditional coverage."""
    data = pd.concat([return_series, var_series], axis=1, join="inner").dropna()
    hits = (data.iloc[:, 0] < data.iloc[:, 1]).to_numpy().astype(int)
    n, x, p = hits.size, int(hits.sum()), 1 - level
    if n < 2:
        raise ValueError("not enough observations to backtest")
    pof = max(-2 * (_log_lik(x, n, p) - _log_lik(x, n, x / n)), 0.0)
    pairs = hits[:-1] * 2 + hits[1:]
    n00, n01, n10, n11 = np.bincount(pairs, minlength=4)
    pooled = (n01 + n11) / (n - 1)
    free = (_log_lik(n01, n00 + n01, n01 / max(n00 + n01, 1))
            + _log_lik(n11, n10 + n11, n11 / max(n10 + n11, 1)))
    ind = max(-2 * (_log_lik(n01 + n11, n - 1, pooled) - free), 0.0)
    return {"observations": n, "violations": x, "expected": n * p, "violation_rate": x / n,
            "kupiec_p": float(chi2.sf(pof, 1)), "independence_p": float(chi2.sf(ind, 1)),
            "conditional_coverage_p": float(chi2.sf(pof + ind, 2))}
