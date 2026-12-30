# Python Financial Analytics

![tests](https://github.com/milton-rubin/Python-Financial-Analytics/actions/workflows/tests.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-1f3a5f)
![License](https://img.shields.io/badge/License-MIT-2a9d8f)

> **Resumen (ES).** Herramientas en Python para riesgo de mercado (VaR y backtesting), regímenes
> de volatilidad, estrategias con costos, renta fija, portafolios y series de tiempo. Los
> resultados publicados usan **datos simulados**.

## Contents

| Module | What it does |
|---|---|
| `data` | Load, clean (with a quality report) and simulate price data; optional download |
| `performance` | CAGR, volatility, Sharpe, Sortino, drawdown, Calmar |
| `risk` | Historical, parametric, EWMA and GARCH(1,1) VaR; ES; Kupiec and Christoffersen tests |
| `regimes` | Gaussian hidden Markov model written from scratch (EM and causal filtering) |
| `strategy` | Channel breakout, volatility targeting, HMM filter, backtest with transaction costs |
| `tails` | Walk-forward tail-event probabilities; empirical tail dependence |
| `fixed_income` | Price, yield, duration, convexity, DV01, zero curve bootstrap, Cetes |
| `portfolio` | Minimum variance, maximum Sharpe, risk parity |
| `black_litterman` | Equilibrium priors and posterior expected returns from investor views |
| `econometrics` | Newey–West regression, CAPM, stationarity and ARCH diagnostics |

## Quick start

```bash
git clone https://github.com/milton-rubin/Python-Financial-Analytics.git
cd Python-Financial-Analytics
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest
python examples/run_analysis.py              # writes reports/ including dashboard.html
python examples/run_black_litterman.py       # illustrative posterior-return update
python -m finanalytics my_prices.csv         # risk report for your own data
```

Real market data: `pip install -e ".[market-data]"` and add `--ticker SPY`.
Step-by-step notebook: [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb).

## Black-Litterman portfolio views

The `finanalytics.black_litterman` module combines equilibrium returns implied by market weights
with explicit investor views and their uncertainty. It returns prior expected returns, posterior
expected returns and the conditional covariance of the expected-return estimate. All inputs must
use a consistent annual frequency.

```python
from finanalytics.black_litterman import posterior_returns

result = posterior_returns(
    covariance=annual_covariance,
    market_weights=market_weights,
    pick_matrix=views_matrix,
    views=views_vector,
    view_covariance=views_uncertainty,
)
print(result["posterior_returns"])
```

The example `examples/run_black_litterman.py` uses illustrative synthetic moments and a single
relative-return view. Posterior returns are model outputs conditional on the inputs, not forecasts
or investment recommendations. The posterior covariance returned here describes uncertainty in
the expected-return estimate; it is not the full predictive covariance of realized returns.

## Demonstration output (simulated data)

| 99% VaR model | Violations (15 expected) | Kupiec p-value |
|---|---|---|
| Historical | 24 | 0.032 |
| Parametric normal | 32 | 0.000 |
| EWMA | 28 | 0.003 |
| GARCH(1,1) | 25 | 0.018 |

![VaR backtest](reports/figures/var_backtest.png)

**Interpretation.** All four models are rejected at 5%: the simulated process has fat tails and
abrupt regime changes that each of them underestimates, the normal parametric model most of all.
The tail-event model ranks risky days reasonably (AUC 0.71) but its Brier skill is slightly
negative, so its probabilities are no better than the historical frequency. Neither result is
presented as a usable model.

## Design choices

- **No look-ahead.** Each VaR forecast uses data up to the previous day, and a test alters a
  future observation to prove that earlier forecasts do not move.
- **Fair comparisons.** All strategies pay the same costs over the same window.
- **Reproducibility.** Seeded simulation; no network needed for tests or examples.

## Limitations

- The strategy section illustrates backtesting mechanics. It is not investment advice, and
  financing costs, slippage and borrow constraints are ignored.
- GARCH uses Gaussian quasi-likelihood and is re-estimated every 20 days.
- Bond functions price on coupon dates and do not handle day-count calendars or accrued interest.
- Maximum Sharpe weights are estimated in sample and are highly unstable.

## Author

Milton Rubin Sánchez · Economist (El Colegio de México)
