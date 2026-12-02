"""Descriptive statistics, stationarity and collinearity (report section 2.3, app Data tab).

Every function takes the aligned dataset (index = Bund dates) and returns a DataFrame, so the
same numbers appear in the app, in reproduce.py and in the report.

Run directly to print all tables and save them to results/:
    python descriptives.py
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller, kpss

from contract import SPEC_SHARE

TARGET = "dy_bp"
LEVEL = "y10"
REGRESSORS = ["x1_d_ust10", "x2_d_bund2y", "x3_d_spread", "x4_d_vix", "x5_dln_brent", "x6_ecb_meeting"]
CONTINUOUS = [TARGET] + REGRESSORS[:-1]  # everything except the 0/1 meeting dummy

LABELS = {
    "y10": "Bund 10y yield (level, %)",
    "dy_bp": "Δ Bund 10y (bp)",
    "x1_d_ust10": "Δ UST 10y, overnight (bp)",
    "x2_d_bund2y": "Δ Bund 2y, t−1 (bp)",
    "x3_d_spread": "Δ euro sovereign spread, t−1 (bp)",
    "x4_d_vix": "Δ VIX, overnight (pts)",
    "x5_dln_brent": "Δ ln Brent, t−1 (%)",
    "x6_ecb_meeting": "ECB meeting day (0/1)",
}


def estimation_sample(df: pd.DataFrame, share: float = SPEC_SHARE) -> pd.DataFrame:
    """First `share` of the sample: the only data allowed to inform specification choices."""
    return df.iloc[: int(round(len(df) * share))]


def summary_table(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """Moments, extremes and the Jarque-Bera normality test for each column."""
    cols = cols or [LEVEL] + CONTINUOUS
    out = {}
    for c in cols:
        x = df[c].dropna()
        jb = stats.jarque_bera(x)
        out[LABELS.get(c, c)] = {
            "N": len(x), "mean": x.mean(), "std": x.std(), "min": x.min(), "max": x.max(),
            "skew": stats.skew(x), "excess kurt.": stats.kurtosis(x),
            "JB stat": jb.statistic, "JB p": jb.pvalue,
        }
    return pd.DataFrame(out).T


def stationarity_table(df: pd.DataFrame, cols: list[str] | None = None, alpha: float = 0.05) -> pd.DataFrame:
    """ADF (H0: unit root) and KPSS (H0: stationary), both with a constant.

    Reading the pair together: ADF rejects and KPSS does not -> stationary;
    ADF does not reject and KPSS rejects -> unit root; anything else -> conflicting.
    KPSS p-values are interpolated from a table and capped to [0.01, 0.10].
    """
    cols = cols or [LEVEL] + CONTINUOUS
    rows = {}
    for c in cols:
        x = df[c].dropna()
        with warnings.catch_warnings():
            # statsmodels >= 0.15 warns that the tuple return will change in 0.16; we unpack
            # only the first fields, which stay the same. KPSS warns when p is off its table.
            warnings.simplefilter("ignore", FutureWarning)
            warnings.simplefilter("ignore", InterpolationWarning)
            adf_stat, adf_p, adf_lags, *_ = adfuller(x, regression="c", autolag="AIC")
            kpss_stat, kpss_p, kpss_lags, _ = kpss(x, regression="c", nlags="auto")
        adf_rej, kpss_rej = adf_p < alpha, kpss_p < alpha
        verdict = ("stationary" if adf_rej and not kpss_rej
                   else "unit root" if kpss_rej and not adf_rej
                   else "conflicting")
        rows[LABELS.get(c, c)] = {
            "ADF stat": adf_stat, "ADF p": adf_p, "ADF lags": adf_lags,
            "KPSS stat": kpss_stat, "KPSS p": kpss_p, "KPSS lags": kpss_lags,
            "verdict": verdict,
        }
    return pd.DataFrame(rows).T


def correlation_table(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """Pearson correlations. Row t regressors vs row t target = predictive correlation."""
    cols = cols or [TARGET] + REGRESSORS
    return df[cols].corr().rename(index=LABELS, columns=LABELS)


def vif_table(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """Variance inflation factor per regressor (regression includes a constant). VIF > 10 is a red flag."""
    cols = cols or REGRESSORS
    X = np.column_stack([np.ones(len(df)), df[cols].to_numpy(float)])
    vifs = [variance_inflation_factor(X, i + 1) for i in range(len(cols))]
    return pd.DataFrame({"VIF": vifs}, index=[LABELS.get(c, c) for c in cols])


def condition_number(df: pd.DataFrame, cols: list[str] | None = None) -> float:
    """Belsley-Kuh-Welsch condition number: regressors plus a constant, each column scaled to
    unit length, ratio of largest to smallest singular value. Above 30 signals serious collinearity."""
    cols = cols or REGRESSORS
    X = np.column_stack([np.ones(len(df)), df[cols].to_numpy(float)])
    X = X / np.linalg.norm(X, axis=0)
    s = np.linalg.svd(X, compute_uv=False)
    return float(s.max() / s.min())


def collinearity_report(df: pd.DataFrame, drop_dates: list[str] | None = None) -> pd.DataFrame:
    """VIFs and condition number on the estimation sample, with and without `drop_dates`
    (by default the April 2020 Brent crash days, where Δ ln Brent hits −64%)."""
    est = estimation_sample(df)
    drop_dates = drop_dates if drop_dates is not None else ["2020-04-21", "2020-04-22", "2020-04-23"]
    trimmed = est.drop(index=pd.to_datetime(drop_dates), errors="ignore")
    out = pd.concat({"all days": vif_table(est), "excl. Apr-2020 Brent": vif_table(trimmed)}, axis=1)
    out.columns = out.columns.droplevel(1)
    out.loc["Condition number"] = [condition_number(est), condition_number(trimmed)]
    return out


if __name__ == "__main__":
    root = Path(__file__).parent
    data = pd.read_csv(root / "data" / "bund_dataset.csv", parse_dates=["date"], index_col="date")
    est = estimation_sample(data)
    pd.set_option("display.width", 200, "display.float_format", "{:.3f}".format)

    tables = {
        "descriptives_summary": summary_table(data),
        "descriptives_stationarity_estimation": stationarity_table(est),
        "descriptives_correlations": correlation_table(data),
        "descriptives_collinearity_estimation": collinearity_report(data),
    }
    print(f"Sample {data.index[0].date()} to {data.index[-1].date()}, N = {len(data)}; "
          f"estimation sample (first {SPEC_SHARE:.0%}) ends {est.index[-1].date()}, N = {len(est)}\n")
    (root / "results").mkdir(exist_ok=True)
    for name, table in tables.items():
        print(f"== {name} ==\n{table}\n")
        table.to_csv(root / "results" / f"{name}.csv")
