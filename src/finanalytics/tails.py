"""Tail-event probabilities and tail dependence."""

import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def tail_features(prices):
    """Predictors known at the close of each day."""
    r = prices.pct_change()
    out = {f"ret_{n}": prices.pct_change(n) for n in (1, 5, 20)}
    out |= {f"vol_{n}": r.rolling(n).std() for n in (5, 20, 60)}
    out["drawdown"] = prices / prices.rolling(252, min_periods=60).max() - 1
    return pd.DataFrame(out)


def walk_forward_tail(prices, quantile=0.05, train=750, step=60):
    """Probability that tomorrow's return falls in the lower tail.

    The tail threshold and the model are re-estimated using past data only.
    Skill is measured against simply predicting the past tail frequency.
    """
    r = prices.pct_change()
    frame = tail_features(prices).assign(next_return=r.shift(-1)).dropna()
    if len(frame) <= train + step:
        raise ValueError("not enough history")
    rows = []
    for start in range(train, len(frame), step):
        past, future = frame.iloc[start - train:start], frame.iloc[start:start + step]
        threshold = past["next_return"].quantile(quantile)
        y = (past["next_return"] <= threshold).astype(int)
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
        with warnings.catch_warnings():
            # newer scikit-learn deprecates C; the bounded requirement keeps it valid
            warnings.simplefilter("ignore", FutureWarning)
            model.fit(past.drop(columns="next_return"), y)
        rows.append(pd.DataFrame({
            "probability": model.predict_proba(future.drop(columns="next_return"))[:, 1],
            "baseline": y.mean(),
            "event": (future["next_return"] <= threshold).astype(int)}, index=future.index))
    out = pd.concat(rows)
    brier = brier_score_loss(out["event"], out["probability"])
    reference = brier_score_loss(out["event"], out["baseline"])
    metrics = {"events": int(out["event"].sum()),
               "auc": float(roc_auc_score(out["event"], out["probability"])),
               "brier": float(brier), "brier_skill": float(1 - brier / reference)}
    return out, metrics


def tail_dependence(x, y, quantile=0.05):
    """Empirical probability that one series is extreme given the other is."""
    df = pd.DataFrame({"x": x, "y": y}).dropna()
    if not 0 < quantile < 0.5 or len(df) * quantile < 5:
        raise ValueError("too few tail observations")
    u = df.rank() / (len(df) + 1)
    lower = ((u["x"] <= quantile) & (u["y"] <= quantile)).mean() / quantile
    upper = ((u["x"] >= 1 - quantile) & (u["y"] >= 1 - quantile)).mean() / quantile
    return {"lower": float(min(lower, 1)), "upper": float(min(upper, 1)),
            "correlation": float(np.corrcoef(df["x"], df["y"])[0, 1])}
