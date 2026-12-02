"""PLACEHOLDER forecasts in the contract format, so the app, plots and reproduce.py can be
built before the real models (Persons A and B) are ready.

The two benchmarks (RW and RollVar20) are the real ones. The "OLS", "ARIMA" and
"GJR-GARCH-t" entries are crude stand-ins, NOT the real models:
  * OLS          -> beta * x1 (overnight US move), beta fitted once on the first 70%
  * ARIMA        -> AR(1) on dy, phi fitted once on the first 70%
  * GJR-GARCH-t  -> RiskMetrics EWMA variance (lambda = 0.94)
Every table made here has fc.attrs["fake"] = True; the app shows a warning banner when it sees it.
Delete this file's use once models.py / forecast.py deliver real forecasts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from contract import HORIZONS, SCHEMES, SPEC_SHARE, validate_forecasts


def _target(dy: np.ndarray, h: int, squared: bool = False) -> np.ndarray:
    """Sum of dy (or dy^2) over rows t..t+h-1; NaN where the window runs past the sample."""
    x = dy ** 2 if squared else dy
    out = np.full(len(x), np.nan)
    csum = np.concatenate([[0.0], np.cumsum(x)])
    out[: len(x) - h + 1] = csum[h:] - csum[: len(x) - h + 1]
    return out


def make_fake_forecasts(df: pd.DataFrame) -> pd.DataFrame:
    """Build placeholder forecasts for every origin after the first SPEC_SHARE of the sample."""
    dy = df["dy_bp"].to_numpy(float)
    n = len(dy)
    n_spec = int(round(n * SPEC_SHARE))
    dates = df.index

    # Parameters fitted ONCE on the specification sample (first 70%), then frozen
    x1 = df["x1_d_ust10"].to_numpy(float)
    beta = np.polyfit(x1[:n_spec], dy[:n_spec], 1)[0]
    phi = np.corrcoef(dy[1:n_spec], dy[: n_spec - 1])[0, 1]

    # Information available at 07:00 on day t: dy up to row t-1
    dy_lag = np.concatenate([[np.nan], dy[:-1]])
    rollvar = pd.Series(dy).rolling(20).var().shift(1).to_numpy()
    ewma = np.empty(n)
    ewma[0] = dy[: n_spec].var()
    for t in range(1, n):
        ewma[t] = 0.94 * ewma[t - 1] + 0.06 * dy[t - 1] ** 2

    rows = []
    for h in HORIZONS:
        real_mean = _target(dy, h)
        real_var = _target(dy, h, squared=True)
        ar_mult = phi * (1 - phi ** h) / (1 - phi)  # sum of the AR(1) path over h steps
        models = {
            ("mean", "RW"): np.zeros(n),
            ("mean", "OLS"): beta * x1,
            ("mean", "ARIMA"): ar_mult * dy_lag,
            ("var", "RollVar20"): h * rollvar,
            ("var", "GJR-GARCH-t"): h * ewma,
        }
        idx = np.arange(n_spec, n - h + 1)
        for (race, model), fcast in models.items():
            realised = real_mean if race == "mean" else real_var
            block = pd.DataFrame({
                "race": race, "model": model, "h": h,
                "origin": dates[idx], "target_date": dates[idx + h - 1],
                "forecast": fcast[idx], "realised": realised[idx],
            })
            for scheme in SCHEMES:
                rows.append(block.assign(scheme=scheme))

    fc = validate_forecasts(pd.concat(rows, ignore_index=True))
    fc.attrs["fake"] = True
    return fc


if __name__ == "__main__":
    from pathlib import Path

    data = pd.read_csv(Path(__file__).parent / "data" / "bund_dataset.csv",
                       parse_dates=["date"], index_col="date")
    fc = make_fake_forecasts(data)
    print(fc.groupby(["race", "model", "h"]).size().rename("n_forecasts").to_string())
