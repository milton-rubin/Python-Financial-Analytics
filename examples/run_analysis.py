"""Run the full analysis and build figures, a results file and an HTML dashboard.

    python examples/run_analysis.py                  # synthetic data
    python examples/run_analysis.py --ticker SPY     # real data, needs yfinance
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns
from plotly.subplots import make_subplots

from finanalytics import (
    data,
    econometrics,
    fixed_income,
    performance,
    portfolio,
    risk,
    strategy,
    tails,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def md(df, digits=4):
    df = df.reset_index()
    rows = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * df.shape[1]]
    for record in df.itertuples(index=False, name=None):
        rows.append("| " + " | ".join(
            f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in record) + " |")
    return "\n".join(rows)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--ticker", help="download a real series instead of simulating one")
    ticker = args.parse_args().ticker
    (REPORTS / "figures").mkdir(parents=True, exist_ok=True)
    ohlc = data.download(ticker, "2016-01-01") if ticker else data.simulate_prices(2_000)
    source = f"{ticker} (Yahoo Finance)" if ticker else "simulated data (seed 42)"
    r = performance.returns(ohlc["close"])

    # Value at Risk: four models over exactly the same out-of-sample days
    forecasts = pd.DataFrame({m: risk.rolling_var(r, 0.99, m) for m in risk.METHODS}).dropna()
    actual = r.loc[forecasts.index]
    var_table = pd.DataFrame(
        {m: risk.backtest(actual, forecasts[m], 0.99) for m in risk.METHODS}).T
    counts = ["observations", "violations"]
    var_table[counts] = var_table[counts].astype(int)

    # Strategies: same costs and same evaluation window for every alternative
    scale = strategy.volatility_scale(r)
    signal = strategy.breakout_signal(ohlc).reindex(r.index)
    direction = strategy.regime_direction(r)
    positions = {
        "buy_and_hold": pd.Series(1.0, index=r.index),
        "breakout": signal,
        "breakout_vol_target": signal * scale,
        "breakout_vol_target_hmm": (signal * scale).where(signal == direction, 0.0),
    }
    window = r.index[500:]
    net = {k: strategy.backtest(r, p.fillna(0)).loc[window] for k, p in positions.items()}
    perf = pd.DataFrame({k: performance.summary(v) for k, v in net.items()}).T

    _, tail_metrics = tails.walk_forward_tail(ohlc["close"])
    diag = pd.DataFrame({"value": econometrics.diagnostics(r)})

    assets = performance.returns(data.simulate_prices(1_500, seed=3, n_assets=5))
    weights = portfolio.compare(assets)
    bonds = pd.DataFrame({y: fixed_income.risk_measures(0.09, y, 0.10) for y in (3, 5, 10, 30)}).T
    bonds.index.name = "years"

    plt.figure(figsize=(9, 4))
    plt.plot(actual.index, actual * 100, lw=0.6, color="#8d99ae", label="daily return")
    for name, color in (("historical", "#1f3a5f"), ("garch", "#e76f51")):
        plt.plot(forecasts.index, forecasts[name] * 100, color=color, label=f"VaR 99% {name}")
    plt.ylabel("%")
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORTS / "figures" / "var_backtest.png", dpi=130)
    plt.close()

    plt.figure(figsize=(6, 5))
    sns.heatmap(assets.corr(), annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1)
    plt.title("Return correlation (simulated assets)")
    plt.tight_layout()
    plt.savefig(REPORTS / "figures" / "correlation.png", dpi=130)
    plt.close()

    board = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                          subplot_titles=("Growth of 1 (net of costs)", "Drawdown",
                                          "Returns and 99% VaR"))
    for name, series in net.items():
        board.add_trace(go.Scatter(x=series.index, y=(1 + series).cumprod(), name=name), 1, 1)
        board.add_trace(go.Scatter(x=series.index, y=performance.drawdown(series), name=name,
                                   showlegend=False), 2, 1)
    board.add_trace(go.Scatter(x=actual.index, y=actual, name="return", mode="markers",
                               marker={"size": 3, "color": "#8d99ae"}), 3, 1)
    for name in risk.METHODS:
        board.add_trace(go.Scatter(x=forecasts.index, y=forecasts[name], name=f"VaR {name}"), 3, 1)
    board.update_layout(height=900, template="plotly_white",
                        title=f"Risk dashboard: {source}")
    board.write_html(REPORTS / "dashboard.html", include_plotlyjs="cdn")

    sections = [
        "# Results", f"Data: **{source}**. Regenerate with `python examples/run_analysis.py`.",
        "## VaR backtest (99%, 500-day window)", md(var_table),
        "## Strategy comparison (5 bp cost per unit traded)", md(perf),
        "## Next-day lower-tail model, walk-forward", md(pd.DataFrame({"value": tail_metrics})),
        "## Time series diagnostics", md(diag),
        "## Portfolio weights (in-sample, 5 simulated assets)", md(weights),
        "## Bond risk measures (9% semi-annual coupon, 10% yield)", md(bonds),
    ]
    (REPORTS / "results.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    print("\n\n".join(sections))


if __name__ == "__main__":
    main()
