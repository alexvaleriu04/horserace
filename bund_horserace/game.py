"""Game logic for the "Follow the Sun" Play tab. Pure functions, no Streamlit, so it can be tested.

The game replays real forecast origins from the evaluation window. At each origin the player sees
what a trader would see at 07:00 Dublin time (the chart up to yesterday and the overnight dashboard),
calls today's Bund change in bp and a volatility regime, and is scored against the models' own
out-of-sample forecasts from reproduce.py (the same CSVs the Analyst tab uses).

Volatility regimes
------------------
Calm / Normal / Stormy are the terciles of |dy| on the ESTIMATION window only (no look-ahead).
Daily changes are whole basis points, so the cut-offs are integers and the three regimes are not
exactly one third each; the shares are reported.

A variance forecast sigma^2 is turned into a regime call by asking which regime is most likely if
dy ~ N(0, sigma^2), using a continuity correction of 0.5 bp because |dy| is an integer. This is
applied identically to GARCH and to the constant-variance benchmark, so the comparison is fair.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import config as cfg
import evaluation as ev


# ---------------------------------------------------------------- regimes
def regime_thresholds(dy_est: pd.Series) -> tuple[float, float]:
    """Tercile cut-offs (q1, q2) of |dy| on the estimation window."""
    a = np.abs(np.asarray(dy_est, float))
    return float(np.quantile(a, 1 / 3)), float(np.quantile(a, 2 / 3))


def regime_of(abs_change: float, thr: tuple[float, float]) -> str:
    """Calm if |dy| <= q1, Normal if q1 < |dy| <= q2, Stormy otherwise."""
    q1, q2 = thr
    if abs_change <= q1:
        return cfg.REGIMES[0]
    return cfg.REGIMES[1] if abs_change <= q2 else cfg.REGIMES[2]


def regime_shares(dy_est: pd.Series, thr: tuple[float, float]) -> pd.Series:
    """Share of estimation-window days in each regime (not exactly 1/3 because of ties)."""
    labels = [regime_of(abs(x), thr) for x in dy_est]
    return pd.Series(labels).value_counts(normalize=True).reindex(cfg.REGIMES, fill_value=0.0)


def regime_probs(sigma2: float, thr: tuple[float, float]) -> np.ndarray:
    """P(Calm), P(Normal), P(Stormy) if dy ~ N(0, sigma2), with a 0.5 bp continuity correction."""
    s = np.sqrt(sigma2)
    q1, q2 = thr
    p_calm = 2 * stats.norm.cdf((q1 + 0.5) / s) - 1
    p_le_q2 = 2 * stats.norm.cdf((q2 + 0.5) / s) - 1
    return np.array([p_calm, p_le_q2 - p_calm, 1 - p_le_q2])


def model_regime(sigma2: float, thr: tuple[float, float]) -> str:
    """The regime a variance forecast considers most likely."""
    return cfg.REGIMES[int(np.argmax(regime_probs(sigma2, thr)))]


# ---------------------------------------------------------------- rounds
def draw_origins(dates: pd.DatetimeIndex, rounds: int, seed: int | None = None) -> list[pd.Timestamp]:
    """Random forecast origins from the evaluation window, without replacement, in date order."""
    if rounds < 1 or rounds > len(dates):
        raise ValueError(f"rounds must be between 1 and {len(dates)}")
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(dates), size=rounds, replace=False)
    return sorted(dates[picks])


def score_round(call_bp: float, call_regime: str, origin: pd.Timestamp,
                fc: pd.DataFrame, vf: pd.DataFrame, thr: tuple[float, float]) -> dict:
    """Everything revealed after the player's call at one origin (h = 1 forecasts)."""
    actual = float(fc.at[origin, "actual"])
    true_regime = regime_of(abs(actual), thr)
    garch_regime = model_regime(float(vf.at[origin, "garch"]), thr)
    bench_regime = model_regime(float(vf.at[origin, "const_var"]), thr)
    calls = {"You": call_bp, "OLS": fc.at[origin, "ols"], "ARIMA": fc.at[origin, "arima"],
             "Random walk": fc.at[origin, "rw"]}
    return {
        "origin": origin, "actual": actual, "true_regime": true_regime,
        "calls": {k: float(v) for k, v in calls.items()},
        "sq_err": {k: (actual - float(v)) ** 2 for k, v in calls.items()},
        "regime_calls": {"You": call_regime, "GARCH": garch_regime, "Constant variance": bench_regime},
        "regime_hit": {"You": call_regime == true_regime, "GARCH": garch_regime == true_regime,
                       "Constant variance": bench_regime == true_regime},
        "garch_sigma": float(np.sqrt(vf.at[origin, "garch"])),
    }


def game_summary(results: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean-call table (RMSE, ratio to the random walk) and regime table (hit rate)."""
    se = pd.DataFrame([r["sq_err"] for r in results])
    rmse = np.sqrt(se.mean())
    mean_tab = pd.DataFrame({"RMSE (bp)": rmse, "Ratio to random walk": rmse / rmse["Random walk"]})
    hits = pd.DataFrame([r["regime_hit"] for r in results])
    reg_tab = pd.DataFrame({"Hits": hits.sum(), "Hit rate": hits.mean()})
    return mean_tab, reg_tab


# ---------------------------------------------------------------- "was it skill?"
def skill_test(results: list[dict]) -> tuple[float, float] | None:
    """Diebold-Mariano test (squared error, h = 1) of the player against the random walk,
    using the project's own evaluation.diebold_mariano. None if the test is undefined
    (fewer than 3 rounds, or identical losses every round).

    A game has only 5-20 rounds, where the N(0,1) approximation of the course DM test is poor, so the
    game uses the Harvey-Leybourne-Newbold small-sample version (t(n-1) critical values). The
    headline results in reproduce.py keep the course version (config.DM_HLN)."""
    se_you = np.array([r["sq_err"]["You"] for r in results])
    se_rw = np.array([r["sq_err"]["Random walk"] for r in results])
    d = se_you - se_rw
    if len(d) < 3 or np.allclose(d, d[0]):
        return None
    return ev.diebold_mariano(se_you, se_rw, h=1, hln=True)


def chance_of_passing(dm_full: float, p_full: int, rounds: int, alpha: float = 0.05) -> float:
    """Approximate probability that a forecaster with OLS's true edge passes the DM test in `rounds`
    rounds. The full-sample DM statistic implies a per-observation effect dm_full / sqrt(P); the
    expected statistic after n rounds is that times sqrt(n). Normal approximation, two-sided test with
    Student-t(n-1) critical values, matching the HLN version used by skill_test."""
    if rounds < 2:
        return float("nan")
    mu = abs(dm_full) / np.sqrt(p_full) * np.sqrt(rounds)
    crit = stats.t.ppf(1 - alpha / 2, df=rounds - 1)
    return float(stats.norm.cdf(mu - crit) + stats.norm.cdf(-mu - crit))


# ---------------------------------------------------------------- the race (running score)
FORECASTERS = ("You", "OLS", "ARIMA", "Random walk")


def race_standings(results: list[dict]) -> pd.DataFrame:
    """Running score after the rounds played so far, one row per forecaster, best first.

    'Lead' is the cumulative squared-error gain over the random walk, sum(e_RW^2 - e_k^2), in bp^2:
    the game version of the cumulative loss differential in the Analyst tab (positive = ahead of
    the random walk). It sets each horse's position on the track."""
    if not results:
        return pd.DataFrame({"Lead (bp²)": 0.0, "RMSE (bp)": np.nan}, index=list(FORECASTERS))
    se = pd.DataFrame([r["sq_err"] for r in results])[list(FORECASTERS)]
    out = pd.DataFrame({"Lead (bp²)": (se["Random walk"].sum() - se.sum()),
                        "RMSE (bp)": np.sqrt(se.mean())})
    return out.sort_values(["Lead (bp²)", "RMSE (bp)"], ascending=[False, True])


def round_winners(result: dict) -> list[str]:
    """Forecaster(s) with the smallest squared error in one round."""
    best = min(result["sq_err"].values())
    return [k for k, v in result["sq_err"].items() if np.isclose(v, best)]


# ---------------------------------------------------------------- demo mode
def demo_origins(fc: pd.DataFrame, df: pd.DataFrame, n: int = 5) -> list[pd.Timestamp]:
    """Fixed, varied forecast origins for presentations (the same every time), chosen by rule from
    the evaluation window: the biggest overnight US move, a volatile day after an ECB decision,
    a calm day, the largest Bund move, and a day on which OLS called the wrong direction."""
    ev_df = df.loc[fc.index]
    picks: list[pd.Timestamp] = []

    def add(candidates: pd.Index) -> None:
        for d in candidates:
            if d not in picks:
                picks.append(d)
                return

    add(ev_df["x1_d_ust10"].abs().sort_values(ascending=False).index)
    add(ev_df[(ev_df[cfg.ECB] == 1)][cfg.TARGET].abs().sort_values(ascending=False).index)
    add(ev_df[(ev_df[cfg.TARGET] == 0)]["x1_d_ust10"].abs().sort_values().index)
    add(ev_df[cfg.TARGET].abs().sort_values(ascending=False).index)
    wrong = fc[(np.sign(fc["ols"]) != np.sign(fc["actual"])) & (fc["actual"].abs() >= 6)]
    add(wrong["actual"].abs().sort_values(ascending=False).index)
    for d in fc.index:                                   # top up if a rule found nothing
        if len(picks) >= n:
            break
        add(pd.Index([d]))
    return sorted(picks[:n])
