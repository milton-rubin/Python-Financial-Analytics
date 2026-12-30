import numpy as np
import pandas as pd
import pytest

from finanalytics.black_litterman import posterior_returns


def inputs():
    assets = ["Equity", "Government Bonds", "Credit"]
    covariance = pd.DataFrame(
        [[0.040, 0.006, 0.012], [0.006, 0.010, 0.004], [0.012, 0.004, 0.022]],
        index=assets, columns=assets,
    )
    weights = pd.Series([0.50, 0.30, 0.20], index=assets)
    p = pd.DataFrame([[1, -1, 0]], index=["Equity_vs_Govt"], columns=assets, dtype=float)
    q = pd.Series([0.025], index=p.index)
    omega = pd.DataFrame([[0.0004]], index=p.index, columns=p.index)
    return covariance, weights, p, q, omega


def test_black_litterman_posterior_moves_toward_confident_view():
    result = posterior_returns(*inputs())
    assert result["posterior_returns"]["Equity"] < result["prior_returns"]["Equity"]
    assert result["posterior_returns"]["Government Bonds"] > result["prior_returns"]["Government Bonds"]
    assert np.linalg.eigvalsh(result["posterior_covariance"]).min() > 0


def test_black_litterman_rejects_weights_that_do_not_sum_to_one():
    cov, weights, p, q, omega = inputs()
    weights.iloc[0] = 0.8
    with pytest.raises(ValueError, match="sum to one"):
        posterior_returns(cov, weights, p, q, omega)


def test_black_litterman_rejects_non_positive_tau():
    with pytest.raises(ValueError, match="tau"):
        posterior_returns(*inputs(), tau=0)
