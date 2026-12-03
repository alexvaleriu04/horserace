"""In-sample analysis on the ESTIMATION window only (rows 0..R-1).
Everything chosen here (ARIMA order, GARCH spec) is frozen before forecasting."""
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch import arch_model
from scipy import stats
from statsmodels.stats.diagnostic import (acorr_breusch_godfrey, acorr_ljungbox,
                                          het_arch, het_breuschpagan, linear_reset)
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, kpss

import config as cfg

warnings.filterwarnings("ignore", category=FutureWarning)   # statsmodels 0.15 tuple-return notices


# ---------------------------------------------------------------- descriptives
def descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    cols = [cfg.TARGET, *cfg.X_COLS]
    rows = {}
    for c in cols:
        x = df[c]
        jb, jb_p = stats.jarque_bera(x)
        rows[c] = {"mean": x.mean(), "sd": x.std(), "min": x.min(), "max": x.max(),
                   "skew": stats.skew(x), "ex_kurt": stats.kurtosis(x),
                   "JB": jb, "JB_p": jb_p, "share_zero": (x == 0).mean()}
    return pd.DataFrame(rows).T


def unit_root_tests(df: pd.DataFrame) -> pd.DataFrame:
    """ADF (H0: unit root) and KPSS (H0: stationary). Agreement = clear verdict."""
    series = {"y10 (level)": df[cfg.LEVEL], cfg.TARGET: df[cfg.TARGET]}
    series.update({c: df[c] for c in cfg.X_COLS if c != "x6_ecb_meeting"})
    rows = {}
    for name, x in series.items():
        adf_stat, adf_p, *_ = adfuller(x, autolag="AIC", regression="c")
        with warnings.catch_warnings():          # KPSS warns when p is outside its table
            warnings.simplefilter("ignore")
            kpss_stat, kpss_p, *_ = kpss(x, regression="c", nlags="auto")
        verdict = ("stationary" if adf_p < 0.05 and kpss_p > 0.05 else
                   "unit root" if adf_p >= 0.05 and kpss_p <= 0.05 else "mixed")
        rows[name] = {"ADF": adf_stat, "ADF_p": adf_p, "KPSS": kpss_stat,
                      "KPSS_p": kpss_p, "verdict": verdict}
    return pd.DataFrame(rows).T


def collinearity(df: pd.DataFrame):
    X = df[cfg.X_COLS]
    Xc = sm.add_constant(X)
    vif = pd.Series([variance_inflation_factor(Xc.values, i + 1) for i in range(X.shape[1])],
                    index=cfg.X_COLS, name="VIF")
    # condition number of the standardised regressor matrix (Belsley: > 30 is a concern)
    Z = (X - X.mean()) / X.std()
    cond = np.linalg.cond(Z.values)
    return X.corr(), vif, cond


# ---------------------------------------------------------------- OLS
def fit_ols(df: pd.DataFrame, cols=None):
    """OLS with Newey-West (HAC) standard errors. Rows with a missing regressor
    (row 0 for the own lag) are dropped."""
    cols = cols or cfg.X_COLS
    data = df[[cfg.TARGET, *cols]].dropna()
    X = sm.add_constant(data[cols])
    return sm.OLS(data[cfg.TARGET], X).fit(cov_type="HAC",
                                            cov_kwds={"maxlags": cfg.HAC_LAGS_INSAMPLE})


def coef_table(res) -> pd.DataFrame:
    ci = res.conf_int()
    return pd.DataFrame({"coef": res.params, "HAC se": res.bse, "z": res.tvalues,
                         "p": res.pvalues, "CI 2.5%": ci[0], "CI 97.5%": ci[1]})


def ols_diagnostics(res) -> pd.Series:
    resid = res.resid
    ols_plain = sm.OLS(res.model.endog, res.model.exog).fit()   # tests need non-robust fit
    bg = acorr_breusch_godfrey(ols_plain, nlags=5)
    bp = het_breuschpagan(resid, res.model.exog)   # White's test is rank-deficient with a 0/1 dummy
    jb = stats.jarque_bera(resid)
    reset = linear_reset(ols_plain, power=2, use_f=True)
    lb = acorr_ljungbox(resid, lags=[10], return_df=True)
    return pd.Series({
        "R2": res.rsquared, "adj_R2": res.rsquared_adj,
        "Breusch-Godfrey(5) p": bg[1], "Breusch-Pagan p": bp[1],
        "Jarque-Bera p": jb[1], "RESET p": float(reset.pvalue),
        "Ljung-Box(10) p": lb["lb_pvalue"].iloc[0],
        "ARCH-LM(5) p on resid": het_arch(resid, nlags=5)[1],
    })


# ---------------------------------------------------------------- ARIMA
def select_arima(y: pd.Series):
    """Grid search ARMA(p,q) with constant on dy, choose by BIC."""
    grid = []
    for p in range(cfg.ARIMA_MAX_P + 1):
        for q in range(cfg.ARIMA_MAX_Q + 1):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = ARIMA(y.values, order=(p, 0, q), trend="c").fit()
            grid.append({"p": p, "q": q, "AIC": r.aic, "BIC": r.bic})
    table = pd.DataFrame(grid).sort_values("BIC").reset_index(drop=True)
    best = (int(table.loc[0, "p"]), 0, int(table.loc[0, "q"]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        best_res = ARIMA(y.values, order=best, trend="c").fit()
    lb = acorr_ljungbox(best_res.resid, lags=[5, 10, 20], return_df=True)
    return best, table, best_res, lb


def fit_arima(y: pd.Series, order):
    """Fit one given ARMA order (used for the sensitivity model)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = ARIMA(y.values, order=order, trend="c").fit()
    lb = acorr_ljungbox(res.resid, lags=[5, 10, 20], return_df=True)
    params = pd.DataFrame({"coef": res.params, "se": res.bse, "p": res.pvalues},
                          index=res.param_names)
    return res, params, lb


# ---------------------------------------------------------------- GARCH
GARCH_CANDIDATES = {
    "GARCH(1,1)-N":   dict(vol="GARCH", p=1, o=0, q=1, dist="normal"),
    "GARCH(1,1)-t":   dict(vol="GARCH", p=1, o=0, q=1, dist="t"),
    "GJR(1,1,1)-t":   dict(vol="GARCH", p=1, o=1, q=1, dist="t"),
    "EGARCH(1,1,1)-t": dict(vol="EGARCH", p=1, o=1, q=1, dist="t"),
}


def arch_lm(y: pd.Series, lags=(5, 10)) -> pd.DataFrame:
    e = y - y.mean()
    return pd.DataFrame({f"lags={L}": dict(zip(["LM", "LM_p", "F", "F_p"], het_arch(e, nlags=L)))
                         for L in lags}).T


def select_garch(y: pd.Series):
    """Fit each candidate (constant mean) and pick the lowest BIC."""
    rows, fits = [], {}
    for name, spec in GARCH_CANDIDATES.items():
        res = arch_model(y.values, mean="Constant", **spec).fit(disp="off")
        fits[name] = res
        rows.append({"model": name, "loglik": res.loglikelihood, "AIC": res.aic, "BIC": res.bic})
    table = pd.DataFrame(rows).sort_values("BIC").reset_index(drop=True)
    best = table.loc[0, "model"]
    res = fits[best]
    z = res.std_resid[~np.isnan(res.std_resid)]
    diag = pd.Series({
        "Ljung-Box(10) p on z": acorr_ljungbox(z, lags=[10], return_df=True)["lb_pvalue"].iloc[0],
        "Ljung-Box(10) p on z^2": acorr_ljungbox(z ** 2, lags=[10], return_df=True)["lb_pvalue"].iloc[0],
        "ARCH-LM(5) p on z": het_arch(z, nlags=5)[1],
    })
    return best, table, res, diag
