"""Illustrative Black-Litterman update using synthetic annual moments."""
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from finanalytics.black_litterman import posterior_returns  # noqa: E402

assets = ["Mexican Equities", "Government Bonds", "Investment Grade Credit"]
cov = pd.DataFrame(
    [[0.045, 0.004, 0.010], [0.004, 0.012, 0.005], [0.010, 0.005, 0.022]],
    index=assets, columns=assets,
)
weights = pd.Series([0.45, 0.35, 0.20], index=assets)
p = pd.DataFrame([[1, -1, 0]], index=["Equities_outperform_govt"], columns=assets, dtype=float)
q = pd.Series([0.03], index=p.index)  # annual relative-return view, illustrative only
omega = pd.DataFrame([[0.0009]], index=p.index, columns=p.index)
result = posterior_returns(cov, weights, p, q, omega)
summary = pd.concat([result["prior_returns"], result["posterior_returns"]], axis=1)
print("Illustrative annual expected returns (not forecasts):")
print((summary * 100).round(2).to_string() + " %")
Path("reports").mkdir(exist_ok=True)
summary.to_csv("reports/black_litterman_expected_returns.csv")
print("\nSaved reports/black_litterman_expected_returns.csv.")
