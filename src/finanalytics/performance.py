"""Return and risk-adjusted performance measures."""

import numpy as np
import pandas as pd


def returns(prices):
    return prices.pct_change().dropna()


def drawdown(return_series):
    wealth = (1 + return_series).cumprod()
    peak = wealth.cummax().clip(lower=1.0)
    return wealth / peak - 1


def summary(return_series, rf=0.0, periods=252):
    """CAGR, volatility, Sharpe, Sortino, maximum drawdown and Calmar."""
    r = pd.Series(return_series).dropna()
    if len(r) < 2:
        raise ValueError("need at least two returns")
    excess = r - rf / periods
    growth = float((1 + r).prod())
    cagr = growth ** (periods / len(r)) - 1 if growth > 0 else -1.0
    vol = float(r.std() * np.sqrt(periods))
    downside = float(np.sqrt((np.minimum(excess, 0) ** 2).mean()) * np.sqrt(periods))
    mdd = float(drawdown(r).min())
    annual_excess = float(excess.mean() * periods)
    return {"cagr": cagr, "volatility": vol,
            "sharpe": annual_excess / vol if vol else np.nan,
            "sortino": annual_excess / downside if downside else np.nan,
            "max_drawdown": mdd, "calmar": cagr / -mdd if mdd < 0 else np.nan}
