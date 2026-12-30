import numpy as np
import pandas as pd
import pytest

from finanalytics import data, econometrics, performance, portfolio, regimes, risk, strategy, tails
from finanalytics import fixed_income as fi
from finanalytics.__main__ import main


@pytest.fixture(scope="module")
def ohlc():
    return data.simulate_prices(1500)


@pytest.fixture(scope="module")
def rets(ohlc):
    return performance.returns(ohlc["close"])


def test_cleaning_reports_problems():
    idx = ["2024-01-02", "2024-01-01", "2024-01-02", "2024-01-03"]
    clean, report = data.clean_prices(pd.DataFrame({"p": [10, 9, 11, -1]}, index=idx))
    assert report["duplicate_dates"] == 1 and report["non_positive"] == 1
    assert clean["p"].tolist() == [9, 11, 11]


def test_drawdown_and_summary():
    r = pd.Series([0.1, -0.5, 0.2])
    assert performance.drawdown(r).min() == pytest.approx(-0.5)
    assert performance.summary(r)["max_drawdown"] == pytest.approx(-0.5)


def test_normal_var_es():
    x = np.random.default_rng(0).normal(0, 0.01, 200_000)
    var, es = risk.var_es(x, 0.99, "parametric")
    assert var == pytest.approx(-0.02326, rel=0.02)
    assert es == pytest.approx(-0.02665, rel=0.02)


def test_garch_recovers_parameters():
    rng = np.random.default_rng(1)
    h, x = 1e-4, []
    for _ in range(6000):
        x.append(np.sqrt(h) * rng.standard_normal())
        h = 5e-6 + 0.08 * x[-1] ** 2 + 0.87 * h
    _, alpha, beta = risk.fit_garch(x)
    assert alpha == pytest.approx(0.08, abs=0.03)
    assert beta == pytest.approx(0.87, abs=0.05)


@pytest.mark.parametrize("method", risk.METHODS)
def test_var_forecasts_never_use_the_day_being_forecast(rets, method):
    base = risk.rolling_var(rets, method=method, window=500)
    changed = rets.copy()
    changed.iloc[900] = -0.5
    after = risk.rolling_var(changed, method=method, window=500)
    pd.testing.assert_series_equal(base.iloc[:901], after.iloc[:901])


def test_backtest_counts_and_pvalues():
    r = pd.Series([-0.05 if i % 100 == 0 else 0.0 for i in range(1000)])
    out = risk.backtest(r, pd.Series(-0.01, index=r.index), 0.99)
    assert out["violations"] == 10 and out["kupiec_p"] == pytest.approx(1.0)


def test_hmm_separates_volatility_regimes():
    rng = np.random.default_rng(2)
    x = np.r_[rng.normal(0, 1, 600), rng.normal(0, 5, 600)]
    model = regimes.GaussianHMM(2).fit(x)
    probs = model.filter(x)
    turbulent = int(np.argmax(model.vars_[:, 0]))
    assert probs[:550, turbulent].mean() < 0.05
    assert probs[650:, turbulent].mean() > 0.95
    assert (np.diff(model.history_) > -1e-6).all()


def test_backtest_lags_the_position():
    r = pd.Series([0.1, 0.2, 0.3])
    out = strategy.backtest(r, pd.Series([1.0, 0.0, 0.0]), cost=0.0)
    assert out.tolist() == pytest.approx([0.0, 0.2, 0.0])


def test_signals_are_causal(ohlc):
    full = strategy.breakout_signal(ohlc)
    pd.testing.assert_series_equal(full.iloc[:800], strategy.breakout_signal(ohlc.iloc[:800]))


def test_tail_model_and_dependence(ohlc, rets):
    probs, metrics = tails.walk_forward_tail(ohlc["close"])
    assert probs["probability"].between(0, 1).all() and 0 <= metrics["auc"] <= 1
    same = tails.tail_dependence(rets, rets)
    assert same["lower"] > 0.9 and same["correlation"] == pytest.approx(1)


def test_bond_identities():
    assert fi.price(0.08, 5, 0.08) == pytest.approx(100)
    assert fi.yield_to_maturity(fi.price(0.06, 7, 0.09), 0.06, 7) == pytest.approx(0.09)
    zero = fi.risk_measures(0.0, 4, 0.07, frequency=1)
    assert zero["macaulay"] == pytest.approx(4)
    m = fi.risk_measures(0.08, 10, 0.09)
    bumped = fi.price(0.08, 10, 0.0901)
    assert m["price"] - bumped == pytest.approx(m["dv01"], rel=0.01)


def test_bootstrap_reprices_par_bonds():
    par = [0.09, 0.095, 0.10, 0.102]
    discounts, _ = fi.bootstrap_zero(par)
    for n, c in enumerate(par, start=1):
        assert c / 2 * discounts[:n].sum() + discounts[n - 1] == pytest.approx(1)


def test_cetes_round_trip():
    p = fi.cetes_price(0.10, 182)
    assert p == pytest.approx(10 / (1 + 0.10 * 182 / 360))
    assert fi.cetes_yield(p, 182) == pytest.approx(0.10)


def test_portfolio_weights():
    r = performance.returns(data.simulate_prices(1200, n_assets=4))
    w = portfolio.compare(r)
    assert np.allclose(w.sum(), 1) and (w.to_numpy() >= -1e-9).all()
    assert np.allclose(portfolio.risk_contributions(w["risk_parity"], r.cov()), 0.25, atol=1e-3)
    cov = r.cov().to_numpy()
    low, equal = (w[k].to_numpy() for k in ("min_variance", "equal"))
    assert low @ cov @ low <= equal @ cov @ equal + 1e-12


def test_capm_beta(rets):
    out = econometrics.capm(1.5 * rets, rets)
    assert out["beta"] == pytest.approx(1.5) and out["r_squared"] == pytest.approx(1)


def test_command_line_report(tmp_path, capsys):
    frame = data.simulate_prices(300, n_assets=2).rename_axis("date")
    frame.to_csv(tmp_path / "p.csv")
    main([str(tmp_path / "p.csv"), "--out", str(tmp_path / "out.csv")])
    assert "sharpe" in capsys.readouterr().out and (tmp_path / "out.csv").exists()
