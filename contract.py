"""Forecast contract: the one table every model hands to evaluation, the app and reproduce.py.

Persons A and B produce forecasts in this format; Person C's code (app, plots, reproduce.py)
only ever reads this format. If a model's output passes `validate_forecasts`, it plugs in.

Timing convention (matches data/bund_dataset.csv)
-------------------------------------------------
Row t of the dataset holds everything known at 07:00 Dublin time on Bund trading day t:
the regressors are ALREADY lagged (overnight US move, yesterday's Bund 2y, ...).
Do NOT add another .shift(1).

* origin       = date of row t (the forecast is made at 07:00 that morning)
* h = 1 target = dy_bp on row t                       (close t-1 -> close t)
* h = 5 target = sum of dy_bp over rows t, ..., t+4   (close t-1 -> close t+4)
* target_date  = date of the last row in the target window (row t+h-1)

Mean race:     forecast and realised are yield changes in basis points.
Variance race: forecast is the predicted variance (bp^2) over the target window;
               realised is dy^2 (h = 1) or the sum of dy^2 over the 5 days (h = 5).
"""

from __future__ import annotations

import pandas as pd

COLUMNS = [
    "race",         # "mean" or "var"
    "model",        # e.g. "RW", "OLS", "ARIMA", "GJR-GARCH-t", "RollVar20"
    "h",            # 1 or 5
    "scheme",       # "rolling" or "expanding"
    "origin",       # pd.Timestamp: forecast made at 07:00 on this Bund day
    "target_date",  # pd.Timestamp: last day of the target window
    "forecast",     # float
    "realised",     # float
]

RACES = ("mean", "var")
HORIZONS = (1, 5)
SCHEMES = ("rolling", "expanding")

# Benchmark that every model in a race is compared with (loss ratios, DM tests)
BENCHMARK = {"mean": "RW", "var": "RollVar20"}

# Share of the sample on which every specification is chosen and then frozen.
# 0.70 = the shortest estimation window the app's slider allows (eval share 30%),
# so the frozen specs are legal for every evaluation window from 20% to 30%.
SPEC_SHARE = 0.70


def validate_forecasts(fc: pd.DataFrame) -> pd.DataFrame:
    """Check a forecast table against the contract. Returns it sorted; raises ValueError if broken."""
    missing = [c for c in COLUMNS if c not in fc.columns]
    if missing:
        raise ValueError(f"forecast table is missing columns: {missing}")

    problems = []
    if not fc["race"].isin(RACES).all():
        problems.append(f"race must be one of {RACES}")
    if not fc["h"].isin(HORIZONS).all():
        problems.append(f"h must be one of {HORIZONS}")
    if not fc["scheme"].isin(SCHEMES).all():
        problems.append(f"scheme must be one of {SCHEMES}")
    if fc[["forecast", "realised"]].isna().any().any():
        problems.append("forecast/realised contain NaN")
    if (fc["target_date"] < fc["origin"]).any():
        problems.append("target_date before origin")
    var = fc["race"] == "var"
    if (fc.loc[var, "forecast"] <= 0).any():
        problems.append("variance forecasts must be > 0 (QLIKE takes their log)")
    dup = fc.duplicated(["race", "model", "h", "scheme", "origin"])
    if dup.any():
        problems.append(f"{int(dup.sum())} duplicated (race, model, h, scheme, origin) rows")
    for race, bench in BENCHMARK.items():
        if (fc["race"] == race).any() and not ((fc["race"] == race) & (fc["model"] == bench)).any():
            problems.append(f"benchmark '{bench}' missing from the {race} race")
    if problems:
        raise ValueError("forecast table breaks the contract: " + "; ".join(problems))

    return fc[COLUMNS].sort_values(["race", "model", "h", "scheme", "origin"]).reset_index(drop=True)


def eval_slice(fc: pd.DataFrame, origins: pd.DatetimeIndex, eval_share: float) -> pd.DataFrame:
    """Keep only forecasts whose origin falls in the last `eval_share` of the sample.

    `origins` is the full list of Bund dates (the dataset index). Because specs are frozen
    on the first SPEC_SHARE of the sample, slicing the tail of one run is equivalent to a
    fresh run with a shorter evaluation window.
    """
    if not 0 < eval_share <= 1 - SPEC_SHARE + 1e-9:
        raise ValueError(f"eval_share must be in (0, {1 - SPEC_SHARE:.2f}]")
    first = origins[len(origins) - int(round(len(origins) * eval_share))]
    return fc[fc["origin"] >= first]
