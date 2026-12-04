"""Load the cleaned dataset produced by data.py and build targets."""
import pandas as pd

import config as cfg


def load_data(path=cfg.DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"], index_col="date").sort_index()
    needed = [cfg.LEVEL, cfg.TARGET, cfg.ECB_MEETING, *[c for c in cfg.X_COLS if c != cfg.ECB]]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    if df[needed].isna().any().any():
        raise ValueError("Dataset contains missing values - fix in data.py")
    # dy must equal the first difference of the level (in bp)
    gap = (df[cfg.LEVEL].diff() * 100 - df[cfg.TARGET]).iloc[1:].abs().max()
    if gap > 1e-8:
        raise ValueError(f"dy_bp does not match 100 * diff(y10) (max gap {gap})")
    # ECB dummy timing: the Bundesbank fixes its reference prices around noon, but the ECB announces at
    # 13:45 CET (14:15 since July 2022), so a decision on day t shows up in dy on the NEXT Bund trading day.
    # The day-after dummy is known at the 07:00 origin (the meeting calendar is published in advance).
    df[cfg.ECB] = df[cfg.ECB_MEETING].shift(1).fillna(0)
    # own lag for the OLS-with-own-lag variant; row 0 has no lag and is skipped by that model
    df[cfg.LAG] = df[cfg.TARGET].shift(1)
    return df


def split_point(n: int, eval_share: float = cfg.EVAL_SHARE) -> int:
    """Row position R of the first forecast origin. Rows 0..R-1 = estimation sample."""
    if not 0.05 <= eval_share <= 0.5:
        raise ValueError("eval_share must be between 0.05 and 0.5")
    return int(round(n * (1 - eval_share)))


def h_step_target(dy: pd.Series, h: int) -> pd.Series:
    """Cumulative change over h days starting at the origin:
    Y^(h)_t = dy_t + ... + dy_{t+h-1} = y10_{t+h-1} - y10_{t-1}.
    The last h-1 values are NaN (not yet observed)."""
    if h == 1:
        return dy.copy()
    return dy[::-1].rolling(h).sum()[::-1]


def check_timing(df: pd.DataFrame) -> pd.DataFrame:
    """Evidence that the regressors are not look-ahead.
    corr(dy_t, x_t)    : the predictive correlation used by the model
    corr(dy_t, x_{t+1}): if x is 'yesterday's move', this is the same-day co-movement
    For x2 (Bund 2y) the second correlation should be large and the first small."""
    out = {}
    for c in cfg.X_COLS:
        out[c] = {
            "corr(dy_t, x_t)": df[cfg.TARGET].corr(df[c]),
            "corr(dy_t, x_t+1)": df[cfg.TARGET].corr(df[c].shift(-1)),
        }
    return pd.DataFrame(out).T.round(3)
