"""Forecast evaluation, written by hand (the brief requires this).

Conventions: loss differential d_t = L(model) - L(benchmark).
Negative mean d (negative DM statistic) => the model beats the benchmark.
"""
import numpy as np
import pandas as pd
from scipy import stats

import config as cfg


# ---------------------------------------------------------------- losses
def squared_error(actual, f):
    return (np.asarray(actual) - np.asarray(f)) ** 2


def absolute_error(actual, f):
    return np.abs(np.asarray(actual) - np.asarray(f))


def qlike(proxy, sigma2):
    """Patton (2011): L = ln(sigma2) + proxy / sigma2. Defined when proxy = 0."""
    sigma2 = np.asarray(sigma2, float)
    if np.any(sigma2 <= 0):
        raise ValueError("variance forecasts must be strictly positive for QLIKE")
    return np.log(sigma2) + np.asarray(proxy) / sigma2


# ---------------------------------------------------------------- long-run variance
def long_run_variance(d, lags: int) -> float:
    """Newey-West (Bartlett kernel) long-run variance of d with bandwidth `lags`.
    For the DM test the bandwidth is h - 1 (Lecture 12, slide 28):
        LRV = gamma_0 + 2 * sum_{k=1}^{h-1} (1 - k/h) * gamma_k
    The Bartlett weights guarantee LRV >= 0. With h = 1 there are no lags and LRV = gamma_0."""
    d = np.asarray(d, float) - np.mean(d)
    P = len(d)
    lrv = d @ d / P                                          # gamma_0
    for k in range(1, lags + 1):
        gamma_k = d[k:] @ d[:-k] / P
        lrv += 2 * (1 - k / (lags + 1)) * gamma_k
    return lrv


# ---------------------------------------------------------------- tests
def diebold_mariano(loss_model, loss_bench, h: int = 1, hln: bool = cfg.DM_HLN):
    """Diebold-Mariano test of equal predictive accuracy (Lecture 12, slides 27-28).
    d_t = L(model) - L(bench);  S = mean(d) / sqrt(LRV / P)  ~  N(0,1) under H0;
    reject at 5% if |S| > 1.96. Two-sided p-value.
    hln=True adds the Harvey-Leybourne-Newbold small-sample correction with t(P-1)
    critical values (robustness check only; with P ~ 945 it changes nothing)."""
    d = np.asarray(loss_model) - np.asarray(loss_bench)
    P = len(d)
    dm = d.mean() / np.sqrt(long_run_variance(d, h - 1) / P)
    if hln:
        dm *= np.sqrt((P + 1 - 2 * h + h * (h - 1) / P) / P)
        p = 2 * stats.t.sf(abs(dm), df=P - 1)
    else:
        p = 2 * stats.norm.sf(abs(dm))
    return dm, p


def clark_west(actual, f_small, f_large, h: int = 1):
    """Clark-West (2007) test for NESTED models (e.g. random walk inside OLS/ARIMA).
    H0: equal MSPE; H1: the larger model is better. One-sided p-value.
    Adjusted differential: (e_small^2) - (e_large^2 - (f_small - f_large)^2)."""
    a, fs, fl = map(np.asarray, (actual, f_small, f_large))
    adj = (a - fs) ** 2 - ((a - fl) ** 2 - (fs - fl) ** 2)
    P = len(adj)
    cw = adj.mean() / np.sqrt(long_run_variance(adj, h - 1) / P)
    return cw, stats.norm.sf(cw)


def mincer_zarnowitz(actual, f, h: int = 1):
    """Regress actual on forecast; Wald test of (alpha, beta) = (0, 1) with HAC covariance."""
    import statsmodels.api as sm
    res = sm.OLS(np.asarray(actual), sm.add_constant(np.asarray(f))).fit(
        cov_type="HAC", cov_kwds={"maxlags": max(h - 1, 1)})
    wald = res.wald_test("const = 0, x1 = 1", scalar=True)
    return {"alpha": res.params[0], "beta": res.params[1],
            "Wald": float(wald.statistic), "p": float(wald.pvalue)}


def hit_rate(actual, f):
    """Share of days where the forecast gets the sign right (zeros excluded)."""
    a, f = np.asarray(actual), np.asarray(f)
    keep = (a != 0) & (f != 0)
    return np.mean(np.sign(a[keep]) == np.sign(f[keep]))


def pesaran_timmermann(actual, f):
    """Pesaran-Timmermann (1992) test of directional accuracy.
    H0: forecast and actual directions are independent. One-sided p-value.
    Days with a zero actual or zero forecast are excluded (sign undefined).
    Returns NaN when the forecast never changes sign (e.g. a constant forecast)."""
    a, f = np.asarray(actual), np.asarray(f)
    keep = (a != 0) & (f != 0)
    up_a, up_f = a[keep] > 0, f[keep] > 0
    n = keep.sum()
    p_hat = np.mean(up_a == up_f)
    py, px = up_a.mean(), up_f.mean()
    p_star = py * px + (1 - py) * (1 - px)
    v_p = p_star * (1 - p_star) / n
    v_star = ((2 * py - 1) ** 2 * px * (1 - px) / n + (2 * px - 1) ** 2 * py * (1 - py) / n
              + 4 * py * px * (1 - py) * (1 - px) / n ** 2)
    if v_p - v_star <= 0:
        return np.nan, np.nan
    pt = (p_hat - p_star) / np.sqrt(v_p - v_star)
    return pt, stats.norm.sf(pt)


# ---------------------------------------------------------------- scoreboards
def mean_scoreboard(fc: pd.DataFrame, h: int, models, pairs=(), bench="rw") -> pd.DataFrame:
    """One row per model: losses, ratios to the benchmark, DM, CW, MZ, direction tests.
    Extra rows 'A vs B' hold head-to-head DM tests (negative = A better)."""
    a = fc["actual"]
    se_b, ae_b = squared_error(a, fc[bench]), absolute_error(a, fc[bench])
    rows = {bench: {"RMSE": np.sqrt(se_b.mean()), "MAE": ae_b.mean(),
                    "RMSE ratio (Theil U)": 1.0, "MAE ratio": 1.0}}
    for m in models:
        if m not in fc:
            continue
        se, ae = squared_error(a, fc[m]), absolute_error(a, fc[m])
        dm, dm_p = diebold_mariano(se, se_b, h)
        dm_ae, dm_ae_p = diebold_mariano(ae, ae_b, h)
        cw, cw_p = clark_west(a, fc[bench], fc[m], h)
        varies = np.std(fc[m]) > 1e-6       # MZ and PT are meaningless for a near-constant forecast
        mz = mincer_zarnowitz(a, fc[m], h) if varies else {"beta": np.nan, "p": np.nan}
        pt, pt_p = pesaran_timmermann(a, fc[m]) if varies else (np.nan, np.nan)
        rows[m] = {"RMSE": np.sqrt(se.mean()), "MAE": ae.mean(),
                   "RMSE ratio (Theil U)": np.sqrt(se.mean() / se_b.mean()),
                   "MAE ratio": ae.mean() / ae_b.mean(),
                   "DM (SE) vs RW": dm, "DM (SE) p": dm_p,
                   "DM (AE) vs RW": dm_ae, "DM (AE) p": dm_ae_p,
                   "CW vs RW": cw, "CW p (1-sided)": cw_p,
                   "MZ beta": mz["beta"], "MZ p": mz["p"],
                   "Hit rate": hit_rate(a, fc[m]), "PT": pt, "PT p (1-sided)": pt_p}
    for m1, m2 in pairs:
        if m1 in fc and m2 in fc:
            dm, p = diebold_mariano(squared_error(a, fc[m1]), squared_error(a, fc[m2]), h)
            rows[f"{m1} vs {m2}"] = {"DM (SE) vs RW": dm, "DM (SE) p": p}
    return pd.DataFrame(rows).T


def variance_scoreboard(vf: pd.DataFrame, h: int, models, pairs=(), bench="const_var") -> pd.DataFrame:
    proxy = vf["proxy"]
    se_b, ql_b = squared_error(proxy, vf[bench]), qlike(proxy, vf[bench])
    rows = {bench: {"RMSE (var)": np.sqrt(se_b.mean()), "QLIKE": ql_b.mean(),
                    "RMSE ratio": 1.0, "QLIKE diff": 0.0}}
    for m in models:
        if m not in vf:
            continue
        se, ql = squared_error(proxy, vf[m]), qlike(proxy, vf[m])
        dm_se, p_se = diebold_mariano(se, se_b, h)
        dm_q, p_q = diebold_mariano(ql, ql_b, h)
        rows[m] = {"RMSE (var)": np.sqrt(se.mean()), "QLIKE": ql.mean(),
                   "RMSE ratio": np.sqrt(se.mean() / se_b.mean()),
                   "QLIKE diff": ql.mean() - ql_b.mean(),   # QLIKE can be negative, so report a difference
                   "DM (SE)": dm_se, "DM (SE) p": p_se,
                   "DM (QLIKE)": dm_q, "DM (QLIKE) p": p_q}
    for m1, m2 in pairs:
        if m1 in vf and m2 in vf:
            dm_q, p_q = diebold_mariano(qlike(proxy, vf[m1]), qlike(proxy, vf[m2]), h)
            dm_se, p_se = diebold_mariano(squared_error(proxy, vf[m1]), squared_error(proxy, vf[m2]), h)
            rows[f"{m1} vs {m2}"] = {"DM (SE)": dm_se, "DM (SE) p": p_se,
                                     "DM (QLIKE)": dm_q, "DM (QLIKE) p": p_q}
    return pd.DataFrame(rows).T


def release_day_breakdown(fc: pd.DataFrame, vf: pd.DataFrame, ecb: pd.Series,
                          mean_models, var_models) -> pd.DataFrame:
    """Losses on days after an ECB decision vs all other days (h = 1 forecasts).
    Mean race: RMSE. Variance race: mean QLIKE. Few meeting days -> descriptive only."""
    d = ecb.reindex(fc.index).astype(bool)
    out = {}
    for label, mask in (("day after ECB decision", d), ("other days", ~d)):
        row = {"n days": int(mask.sum())}
        for m in ("rw", *mean_models):
            if m in fc:
                row[f"RMSE {m}"] = np.sqrt(squared_error(fc["actual"][mask], fc[m][mask]).mean())
        for m in ("const_var", *var_models):
            if m in vf:
                row[f"QLIKE {m}"] = qlike(vf["proxy"][mask], vf[m][mask]).mean()
        out[label] = row
    return pd.DataFrame(out).T


def cumulative_loss_diff(loss_model, loss_bench, index) -> pd.Series:
    """Cumulative sum of L(bench) - L(model): rising line = model is winning."""
    return pd.Series(np.cumsum(np.asarray(loss_bench) - np.asarray(loss_model)), index=index)


def cumulative_loss_table(fc: pd.DataFrame, vf: pd.DataFrame, mean_models, var_models) -> pd.DataFrame:
    """Cumulative loss differentials vs the benchmark for every entrant (SE for the mean,
    QLIKE for the variance). Columns prefixed mean_ / var_."""
    out = {}
    se_b = squared_error(fc["actual"], fc["rw"])
    for m in mean_models:
        if m in fc:
            out[f"mean_{m}"] = cumulative_loss_diff(squared_error(fc["actual"], fc[m]), se_b, fc.index)
    ql_b = qlike(vf["proxy"], vf["const_var"])
    for m in var_models:
        if m in vf:
            out[f"var_{m}"] = cumulative_loss_diff(qlike(vf["proxy"], vf[m]), ql_b, vf.index)
    return pd.DataFrame(out)
