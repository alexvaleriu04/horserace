"""GARCH(1,1)-X with Student-t errors, written by hand because the `arch`
package does not allow exogenous variables in the variance equation.

    dy_t      = mu + e_t,           e_t = sigma_t * z_t,   z_t ~ standardised t(nu)
    sigma2_t  = omega + alpha * e_{t-1}^2 + beta * sigma2_{t-1} + delta * D_t

D_t = ECB meeting dummy for day t (published in advance, so known at the origin).
With delta = 0 this is the plain GARCH(1,1)-t, which gives a likelihood-ratio test.
"""
import numpy as np
from scipy import stats
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import gammaln
from statsmodels.tools.numdiff import approx_hess

PARAM_NAMES = ["mu", "omega", "alpha", "beta", "delta", "nu"]
_BIG = 1e10


def _filter(params, y, d):
    """Conditional variances sigma2_t for t = 0..T-1 (initialised at the sample variance)."""
    mu, omega, alpha, beta, delta, nu = params
    e = y - mu
    s2_0 = e.var()
    drive = omega + delta * d
    drive[0] += alpha * s2_0                     # e_{-1}^2 replaced by its expectation
    drive[1:] += alpha * e[:-1] ** 2
    # sigma2_t = drive_t + beta * sigma2_{t-1}, with sigma2_{-1} = s2_0
    s2, _ = lfilter([1.0], [1.0, -beta], drive, zi=[beta * s2_0])
    return e, s2


def loglik_terms(params, y, d):
    mu, omega, alpha, beta, delta, nu = params
    e, s2 = _filter(params, y, d)
    return (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
            - 0.5 * np.log(s2) - (nu + 1) / 2 * np.log1p(e ** 2 / (s2 * (nu - 2))))


def _neg_loglik(params, y, d):
    mu, omega, alpha, beta, delta, nu = params
    if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 0.9999 or nu <= 2.05:
        return _BIG
    with np.errstate(all="ignore"):
        e, s2 = _filter(params, y, d)
        if np.any(s2 <= 0) or not np.all(np.isfinite(s2)):
            return _BIG
        ll = loglik_terms(params, y, d).sum()
    return -ll if np.isfinite(ll) else _BIG


def fit(y, d, start=None, restrict_delta=False):
    """Maximum likelihood. restrict_delta=True fixes delta = 0 (plain GARCH(1,1)-t)."""
    y = np.asarray(y, float)
    d = np.asarray(d, float)
    if start is None:
        v = y.var()
        start = np.array([y.mean(), 0.05 * v, 0.05, 0.90, 0.0, 8.0])
    start = np.array(start, float)
    if restrict_delta:
        free = [0, 1, 2, 3, 5]
        obj = lambda p: _neg_loglik(np.insert(p, 4, 0.0), y, d)
        res = minimize(obj, start[free], method="Nelder-Mead",
                       options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-6})
        params = np.insert(res.x, 4, 0.0)
    else:
        res = minimize(lambda p: _neg_loglik(p, y, d), start, method="Nelder-Mead",
                       options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-6})
        params = res.x
    return {"params": params, "loglik": -res.fun, "converged": bool(res.success)}


def standard_errors(params, y, d):
    """Inverse of the numerical Hessian of the log-likelihood."""
    y = np.asarray(y, float)
    d = np.asarray(d, float)
    H = approx_hess(params, lambda p: -_neg_loglik(p, y, d))
    try:
        cov = np.linalg.inv(-H)
        return np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        return np.full(len(params), np.nan)


def forecast_variance(params, y_window, d_window, d_future):
    """sum_{k=1..h} E[sigma2_{t+k}] given data up to the origin.
    d_future = ECB dummies for the h forecast days (known in advance)."""
    mu, omega, alpha, beta, delta, nu = params
    e, s2 = _filter(params, np.asarray(y_window, float), np.asarray(d_window, float))
    path = [omega + alpha * e[-1] ** 2 + beta * s2[-1] + delta * d_future[0]]
    for k in range(1, len(d_future)):
        path.append(omega + delta * d_future[k] + (alpha + beta) * path[-1])
    return float(np.sum(path))


def insample_table(y, d):
    """Fit restricted and unrestricted models, return parameter table and LR test."""
    import pandas as pd
    full = fit(y, d)
    restricted = fit(y, d, start=full["params"], restrict_delta=True)
    se = standard_errors(full["params"], y, d)
    z = full["params"] / se
    table = pd.DataFrame({"coef": full["params"], "se": se, "z": z,
                          "p": 2 * stats.norm.sf(np.abs(z))}, index=PARAM_NAMES)
    lr = 2 * (full["loglik"] - restricted["loglik"])
    lr_test = pd.Series({"loglik GARCH-X": full["loglik"], "loglik GARCH (delta=0)": restricted["loglik"],
                         "LR": lr, "LR p (chi2, 1 df)": stats.chi2.sf(lr, 1)})
    return table, lr_test, full["params"]
