"""Regression, factor model and time series diagnostics."""

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import jarque_bera
from statsmodels.tsa.stattools import adfuller


def regression(y, x, hac_lags=5):
    """OLS with Newey-West standard errors."""
    data = pd.concat([pd.Series(y, name="y"), pd.DataFrame(x)], axis=1).dropna()
    design = sm.add_constant(data.drop(columns="y"))
    return sm.OLS(data["y"], design).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})


def capm(asset_returns, market_returns, rf=0.0):
    model = regression(asset_returns - rf / 252, (market_returns - rf / 252).rename("market"))
    return {"alpha_annual": float(model.params["const"] * 252),
            "beta": float(model.params["market"]),
            "beta_p": float(model.pvalues["market"]), "r_squared": float(model.rsquared)}


def diagnostics(series, lags=10):
    """Stationarity, normality, autocorrelation and volatility clustering."""
    x = np.asarray(pd.Series(series).dropna(), dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # statsmodels return type change
        adf_p = adfuller(x, autolag="AIC")[1]
    return {"adf_p": float(adf_p),
            "jarque_bera_p": float(jarque_bera(x)[1]),
            "ljung_box_p": float(acorr_ljungbox(x, lags=[lags])["lb_pvalue"].iloc[0]),
            "arch_effect_p": float(acorr_ljungbox(x**2, lags=[lags])["lb_pvalue"].iloc[0])}
