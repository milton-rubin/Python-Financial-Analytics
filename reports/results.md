# Results

Data: **simulated data (seed 42)**. Regenerate with `python examples/run_analysis.py`.

## VaR backtest (99%, 500-day window)

| index | observations | violations | expected | violation_rate | kupiec_p | independence_p | conditional_coverage_p |
|---|---|---|---|---|---|---|---|
| historical | 1499 | 24 | 14.9900 | 0.0160 | 0.0315 | 0.0580 | 0.0164 |
| parametric | 1499 | 32 | 14.9900 | 0.0213 | 0.0001 | 0.1828 | 0.0003 |
| ewma | 1499 | 28 | 14.9900 | 0.0187 | 0.0026 | 0.3017 | 0.0062 |
| garch | 1499 | 25 | 14.9900 | 0.0167 | 0.0177 | 0.3569 | 0.0393 |

## Strategy comparison (5 bp cost per unit traded)

| index | cagr | volatility | sharpe | sortino | max_drawdown | calmar |
|---|---|---|---|---|---|---|
| buy_and_hold | 0.0815 | 0.1931 | 0.5010 | 0.7630 | -0.3704 | 0.2200 |
| breakout | -0.0550 | 0.1932 | -0.1947 | -0.2536 | -0.4593 | -0.1198 |
| breakout_vol_target | 0.0150 | 0.1762 | 0.1728 | 0.2396 | -0.3833 | 0.0391 |
| breakout_vol_target_hmm | 0.0246 | 0.1426 | 0.2414 | 0.3449 | -0.4078 | 0.0602 |

## Next-day lower-tail model, walk-forward

| index | value |
|---|---|
| events | 46.0000 |
| auc | 0.7115 |
| brier | 0.0375 |
| brier_skill | -0.0048 |

## Time series diagnostics

| index | value |
|---|---|
| adf_p | 0.0000 |
| jarque_bera_p | 0.0000 |
| ljung_box_p | 0.0021 |
| arch_effect_p | 0.0001 |

## Portfolio weights (in-sample, 5 simulated assets)

| index | equal | min_variance | max_sharpe | risk_parity |
|---|---|---|---|---|
| asset_1 | 0.2000 | 0.4910 | 0.0800 | 0.2614 |
| asset_2 | 0.2000 | 0.2286 | 0.0000 | 0.2114 |
| asset_3 | 0.2000 | 0.1512 | 0.3823 | 0.1919 |
| asset_4 | 0.2000 | 0.1067 | 0.5377 | 0.1807 |
| asset_5 | 0.2000 | 0.0225 | 0.0000 | 0.1547 |

## Bond risk measures (9% semi-annual coupon, 10% yield)

| years | price | macaulay | modified | convexity | dv01 |
|---|---|---|---|---|---|
| 3 | 97.4622 | 2.6904 | 2.5623 | 8.2238 | 0.0250 |
| 5 | 96.1391 | 4.1143 | 3.9184 | 19.1449 | 0.0377 |
| 10 | 93.7689 | 6.6816 | 6.3635 | 54.5380 | 0.0597 |
| 30 | 90.5354 | 10.0565 | 9.5776 | 162.6703 | 0.0867 |
