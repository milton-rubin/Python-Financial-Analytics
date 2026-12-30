"""Breakout signals, volatility targeting, regime filter and cost-aware backtest."""

import numpy as np
import pandas as pd

from .regimes import GaussianHMM


def breakout_signal(ohlc, window=55):
    """+1 after a close above the prior N-day high, -1 below the prior low, then hold."""
    upper = ohlc["high"].rolling(window).max().shift(1)
    lower = ohlc["low"].rolling(window).min().shift(1)
    raw = pd.Series(np.nan, index=ohlc.index)
    raw[ohlc["close"] > upper] = 1.0
    raw[ohlc["close"] < lower] = -1.0
    return raw.ffill().fillna(0.0)


def volatility_scale(return_series, target=0.15, window=20, max_leverage=2.0):
    realised = return_series.rolling(window).std() * np.sqrt(252)
    return (target / realised).clip(upper=max_leverage)


def regime_direction(return_series, window=500, refit=20):
    """Sign of next-day expected return under a walk-forward two-state HMM."""
    r = return_series.dropna()
    features = np.column_stack([r, r.rolling(20, min_periods=2).std().bfill()])
    out = pd.Series(np.nan, index=r.index)
    for start in range(window, len(r), refit):
        model = GaussianHMM(2, max_iter=50).fit(features[start - window:start])
        stop = min(start + refit, len(r))
        probs = model.filter(features[start - window:stop])[window:]
        expected = probs @ model.trans_ @ model.state_means()[:, 0]
        out.iloc[start:stop] = np.sign(expected)
    return out.reindex(return_series.index)


def backtest(return_series, target_position, cost=0.0005):
    """Trade at the close: the position decided at *t* earns the return of *t+1*."""
    held = target_position.shift(1).reindex(return_series.index).fillna(0.0)
    turnover = held.diff().abs().fillna(held.abs())
    return (held * return_series - cost * turnover).rename("net_return")
