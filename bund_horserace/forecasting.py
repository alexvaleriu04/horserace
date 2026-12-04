"""Genuine out-of-sample forecasts with a rolling or recursive (expanding) window.

At origin t (row position, R <= t <= n-h) only rows < t of the target are used,
plus regressors in row t, which are known at 07:00 on day t. Model specifications
come from the estimation-window analysis and are frozen here.

Mean race entrants   : rw (benchmark), ols, ols_arx, arima (BIC order), arma11 (sensitivity),
                       arima_garch (AR mean with GARCH errors, from variance_forecasts)
Variance race entrants: const_var (benchmark), ewma (RiskMetrics), garch (BIC spec);
                       garch_x (ECB dummy in the variance) as an appendix extension
"""
import warnings

import numpy as np
import pandas as pd
from arch import arch_model
from statsmodels.tsa.arima.model import ARIMA

import config as cfg
import garchx
from data_io import h_step_target


def _window_start(t: int, scheme: str, window: int) -> int:
    if scheme == "rolling":
        return max(0, t - window)
    if scheme == "recursive":
        return 0
    raise ValueError("scheme must be 'rolling' or 'recursive'")


def origins(n: int, R: int, h: int):
    """Forecast origins: the h-step target Y^(h)_t must be observed."""
    return range(R, n - h + 1)


class _ArimaTracker:
    """Re-estimates an ARMA every k origins and re-filters with fixed parameters in between."""

    def __init__(self, order, refit_every):
        self.order, self.k, self.res = order, refit_every, None

    def forecast(self, i, y_win, h):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self.res is None or i % self.k == 0:
                self.res = ARIMA(y_win, order=self.order, trend="c").fit()
                res_t = self.res
            else:
                res_t = self.res.apply(y_win)
        return res_t.forecast(steps=h).sum()


# ---------------------------------------------------------------- mean race
def mean_forecasts(df, R, h=1, scheme="rolling", window=cfg.ROLL_WINDOW,
                   arima_order=(1, 0, 1), sens_order=cfg.ARIMA_SENSITIVITY_ORDER,
                   include_arima=True):
    """Returns (forecasts DataFrame, OLS coefficient path DataFrame).
    include_arima=False skips both ARIMA models (used for the fast window-sensitivity run)."""
    dy = df[cfg.TARGET].to_numpy(float)
    X = np.column_stack([np.ones(len(df)), df[cfg.X_COLS].to_numpy(float)])
    X_arx = np.column_stack([X, df[cfg.LAG].fillna(0).to_numpy(float)])
    Yh = h_step_target(df[cfg.TARGET], h).to_numpy(float)
    n = len(df)

    arima = _ArimaTracker(arima_order, cfg.ARIMA_REFIT_EVERY)
    sens = _ArimaTracker(sens_order, cfg.ARIMA_REFIT_EVERY)
    rows, betas = [], []
    for i, t in enumerate(origins(n, R, h)):
        s0 = _window_start(t, scheme, window)
        s_end = t - h + 1        # direct h-step OLS: (Y^(h)_s, x_s) complete only for s <= t-h

        b, *_ = np.linalg.lstsq(X[s0:s_end], Yh[s0:s_end], rcond=None)
        s0_arx = max(s0, 1)      # row 0 has no lagged dy
        b_arx, *_ = np.linalg.lstsq(X_arx[s0_arx:s_end], Yh[s0_arx:s_end], rcond=None)

        row = {"actual": Yh[t], "rw": 0.0, "ols": X[t] @ b, "ols_arx": X_arx[t] @ b_arx}
        if include_arima:
            y_win = dy[s0:t]
            row["arima"] = arima.forecast(i, y_win, h)
            row["arma11"] = sens.forecast(i, y_win, h)
        rows.append(row)
        betas.append(b)

    idx = df.index[list(origins(n, R, h))]
    return (pd.DataFrame(rows, index=idx),
            pd.DataFrame(betas, index=idx, columns=["const", *cfg.X_COLS]))


# ---------------------------------------------------------------- volatility race
def ewma_variance(dy: np.ndarray, lam: float = cfg.EWMA_LAMBDA, init_obs: int = 20) -> np.ndarray:
    """RiskMetrics EWMA (Lecture 11, slide 38):  sigma2_t = lam * sigma2_{t-1} + (1 - lam) * dy_{t-1}^2.
    sigma2_t uses only data up to t-1, so it is a genuine forecast for day t (no parameters to estimate,
    no look-ahead). Initialised with the variance of the first `init_obs` days."""
    s2 = np.empty(len(dy))
    s2[0] = dy[:init_obs].var(ddof=1)
    for t in range(1, len(dy)):
        s2[t] = lam * s2[t - 1] + (1 - lam) * dy[t - 1] ** 2
    return s2


def variance_forecasts(df, R, h=1, scheme="rolling", window=cfg.ROLL_WINDOW,
                       garch_spec=None, ar_lags=0, include_garch_x=True,
                       refit_every=cfg.GARCH_REFIT_EVERY, seed=cfg.SEED):
    """Variance of the h-day cumulative change Y^(h)_t; realised proxy (Y^(h)_t)^2.
    Also returns the ARIMA-GARCH mean forecast (AR(ar_lags) mean with the GARCH errors).
    Note: arch supports AR but not MA mean terms, so an ARMA(p,q) order maps to AR(p) here."""
    garch_spec = garch_spec or dict(vol="GARCH", p=1, o=0, q=1, dist="t")
    simulate = garch_spec["vol"] == "EGARCH" and h > 1      # no analytic multi-step EGARCH forecast
    rs = np.random.RandomState(seed)
    mean_kw = dict(mean="AR", lags=ar_lags) if ar_lags > 0 else dict(mean="Constant")

    dy = df[cfg.TARGET].to_numpy(float)
    D = df[cfg.ECB].to_numpy(float)
    ewma = ewma_variance(dy)
    Yh = h_step_target(df[cfg.TARGET], h).to_numpy(float)
    n = len(df)

    rows, g_params, x_params = [], None, None
    for i, t in enumerate(origins(n, R, h)):
        s0 = _window_start(t, scheme, window)
        y_win = dy[s0:t]
        refit = i % refit_every == 0

        # GARCH (BIC-selected spec) via arch, also gives the ARIMA-GARCH mean
        model = arch_model(y_win, **mean_kw, **garch_spec)
        if g_params is None or refit:
            res = model.fit(disp="off")
            g_params = res.params
        else:
            res = model.fix(g_params)
        kw = dict(horizon=h, reindex=False)
        if simulate:
            kw.update(method="simulation", simulations=cfg.EGARCH_SIMS, random_state=rs)
        f = res.forecast(**kw)

        row = {"proxy": Yh[t] ** 2,
               "const_var": h * y_win.var(ddof=1),
               "ewma": h * ewma[t],                     # EWMA forecast is flat across horizons
               "garch": f.variance.to_numpy()[-1].sum(),
               "arima_garch_mean": f.mean.to_numpy()[-1].sum()}

        # GARCH(1,1)-t-X with the ECB dummy in the variance equation (hand-written likelihood)
        if include_garch_x:
            if x_params is None or refit:
                x_params = garchx.fit(y_win, D[s0:t], start=x_params)["params"]
            row["garch_x"] = garchx.forecast_variance(x_params, y_win, D[s0:t], D[t:t + h])
        rows.append(row)

    idx = df.index[list(origins(n, R, h))]
    return pd.DataFrame(rows, index=idx)
