"""Price data: loading, cleaning and seeded simulation."""

import numpy as np
import pandas as pd


def simulate_prices(n_days=2_000, seed=42, n_assets=1):
    """Synthetic daily OHLC (one asset) or close prices (several assets).

    Returns follow a two-regime process with volatility clustering, so that risk
    models have something realistic to disagree about.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-01", periods=n_days)
    state = np.zeros(n_days, dtype=int)
    for t in range(1, n_days):
        stay = 0.99 if state[t - 1] == 0 else 0.96
        state[t] = state[t - 1] if rng.random() < stay else 1 - state[t - 1]
    drift = np.where(state == 0, 0.0006, -0.0010)
    scale = np.where(state == 0, 0.008, 0.022)
    corr = np.full((n_assets, n_assets), 0.35) + 0.65 * np.eye(n_assets)
    shocks = rng.standard_t(6, (n_days, n_assets)) * np.sqrt(4 / 6) @ np.linalg.cholesky(corr).T
    multipliers = np.linspace(1.0, 1.6, n_assets)
    returns = drift[:, None] * multipliers + scale[:, None] * multipliers * shocks
    close = 100 * np.exp(np.cumsum(returns, axis=0))
    if n_assets > 1:
        return pd.DataFrame(close, index=dates,
                            columns=[f"asset_{i + 1}" for i in range(n_assets)])
    close = close[:, 0]
    open_ = np.r_[100, close[:-1]]
    spread = np.abs(rng.normal(0, scale / 2))
    return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) * (1 + spread),
                         "low": np.minimum(open_, close) * (1 - spread), "close": close},
                        index=dates)


def clean_prices(df, max_gap=5, jump_threshold=0.5):
    """Sort, de-duplicate and repair a date-indexed price table.

    Non-positive prices become missing; gaps of up to ``max_gap`` rows are
    forward filled. Large one-day moves are reported, never altered.
    Returns ``(clean, report)``.
    """
    out = df.copy()
    out.index = pd.to_datetime(out.index)
    out = out.sort_index()
    duplicated = out.index.duplicated(keep="last")
    out = out[~duplicated].apply(pd.to_numeric, errors="coerce")
    invalid = int((out <= 0).sum().sum())
    out = out.mask(out <= 0)
    missing = int(out.isna().sum().sum())
    out = out.ffill(limit=max_gap)
    jumps = (out / out.shift(1) - 1).abs() > jump_threshold
    report = {"duplicate_dates": int(duplicated.sum()), "non_positive": invalid,
              "missing": missing, "still_missing": int(out.isna().sum().sum()),
              "large_moves": int(jumps.sum().sum())}
    return out.dropna(), report


def load_csv(path, date_column="date"):
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    if date_column not in df:
        raise KeyError(f"expected a '{date_column}' column")
    return df.set_index(date_column)


def download(ticker, start="2020-01-01"):
    """Optional real data through yfinance (``pip install .[market-data]``)."""
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError("install yfinance to download market data") from exc
    df = yf.download(ticker, start=start, auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"no data returned for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [c.lower() for c in df.columns]
    return df
