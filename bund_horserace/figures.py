"""All figures for the report (and reused by the app). Saved as PNG in outputs/figures/.

Uses matplotlib's object-oriented API (Figure, not pyplot), so nothing pops up and it
works the same in Spyder, Jupyter and the terminal.
"""
import numpy as np
import pandas as pd
import matplotlib.dates as mdates
from matplotlib.figure import Figure
from scipy import stats
from statsmodels.tsa.stattools import acf

import config as cfg

COLORS = {"actual": "#4d4d4d", "rw": "#999999", "ols": "#1f5c99", "ols_arx": "#5b9bd5",
          "arima": "#c0504d", "arma11": "#e69191", "arima_garch": "#8064a2",
          "garch": "#1f5c99", "garch_x": "#5b9bd5", "ewma": "#c0504d", "const_var": "#999999"}
LABELS = {"ols": "OLS", "ols_arx": "OLS + own lag", "arima": "ARIMA (BIC)", "arma11": "ARMA(1,1)",
          "arima_garch": "ARIMA-GARCH", "garch": "GARCH", "garch_x": "GARCH-X (ECB)",
          "ewma": "EWMA (λ = 0.94)", "const_var": "Constant variance", "rw": "Random walk"}


def _save(fig, name):
    cfg.FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = cfg.FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    return path


def _shade_eval(ax, eval_start, end):
    ax.axvspan(eval_start, end, color="#e8e8e8", zorder=0)


def _dates(ax):
    loc = mdates.AutoDateLocator(minticks=3, maxticks=6)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))


# ---------------------------------------------------------------- data figures (Step 1)
def fig_level_and_changes(df, eval_start):
    """Figure 1: the 10y Bund yield and its daily change (volatility clustering)."""
    fig = Figure(figsize=(10, 6))
    ax1, ax2 = fig.subplots(2, 1, sharex=True)
    ax1.plot(df.index, df[cfg.LEVEL], color=COLORS["ols"], lw=1)
    ax1.axvline(eval_start, color="k", ls="--", lw=0.8)
    ax1.set_ylabel("10y yield (%)")
    ax1.set_title("German 10-year Bund yield (shaded: evaluation window)")
    ax2.plot(df.index, df[cfg.TARGET], color=COLORS["actual"], lw=0.5)
    ax2.axvline(eval_start, color="k", ls="--", lw=0.8)
    ax2.set_ylabel("Daily change (bp)")
    ax2.set_title("Daily change Δy: volatility clustering")
    for ax in (ax1, ax2):
        ax.set_xlim(df.index[0], df.index[-1])
        _shade_eval(ax, eval_start, df.index[-1])
        _dates(ax)
    return _save(fig, "fig01_level_and_changes")


def fig_distribution(dy):
    """Figure 2: histogram with normal density, and normal QQ plot (fat tails)."""
    fig = Figure(figsize=(10, 4))
    ax1, ax2 = fig.subplots(1, 2)
    ax1.hist(dy, bins=np.arange(dy.min() - 0.5, dy.max() + 1.5), density=True,
             color=COLORS["ols"], alpha=0.7)
    grid = np.linspace(dy.min(), dy.max(), 400)
    ax1.plot(grid, stats.norm.pdf(grid, dy.mean(), dy.std()), color="k", lw=1, label="Normal")
    ax1.set_xlabel("Δy (bp)")
    ax1.set_title(f"Distribution (excess kurtosis {stats.kurtosis(dy):.1f})")
    ax1.legend()
    (osm, osr), (slope, inter, _) = stats.probplot(dy, dist="norm")
    ax2.scatter(osm, osr, s=4, color=COLORS["ols"])
    ax2.plot(osm, slope * osm + inter, color="k", lw=1)
    ax2.set_xlabel("Normal quantiles")
    ax2.set_ylabel("Sample quantiles (bp)")
    ax2.set_title("Normal QQ plot")
    return _save(fig, "fig02_distribution")


def fig_acf(dy, lags=30):
    """Figure 3: ACF of Δy (no linear dependence) and Δy² (ARCH effects)."""
    fig = Figure(figsize=(10, 4))
    axes = fig.subplots(1, 2)
    band = 1.96 / np.sqrt(len(dy))
    for ax, series, title in ((axes[0], dy, "ACF of Δy"), (axes[1], dy ** 2, "ACF of Δy²")):
        r = acf(series, nlags=lags, fft=True)[1:]
        ax.bar(range(1, lags + 1), r, color=COLORS["ols"], width=0.6)
        ax.axhline(band, color="k", ls="--", lw=0.8)
        ax.axhline(-band, color="k", ls="--", lw=0.8)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel("Lag (days)")
        ax.set_title(title)
    return _save(fig, "fig03_acf")


def fig_spillover(df):
    """Figure 4: Bund change vs overnight US 10y change (the main regressor)."""
    fig = Figure(figsize=(6, 5))
    ax = fig.subplots()
    x, y = df["x1_d_ust10"], df[cfg.TARGET]
    ax.scatter(x, y, s=4, alpha=0.4, color=COLORS["ols"])
    b, a = np.polyfit(x, y, 1)
    grid = np.linspace(x.min(), x.max(), 10)
    ax.plot(grid, a + b * grid, color="k", lw=1)
    ax.set_xlabel("Overnight US 10y change, x1 (bp)")
    ax.set_ylabel("Bund 10y change, Δy (bp)")
    ax.set_title(f"Overnight spillover: slope {b:.2f}, corr {x.corr(y):.2f}")
    return _save(fig, "fig04_spillover_scatter")


# ---------------------------------------------------------------- forecast figures (Step 9)
def fig_forecasts(fc, tag, last=250):
    """Actual vs OLS and ARIMA forecasts over the last `last` origins."""
    sub = fc.iloc[-last:]
    fig = Figure(figsize=(10, 4))
    ax = fig.subplots()
    ax.plot(sub.index, sub["actual"], color=COLORS["actual"], lw=0.8, label="Actual")
    for m in ("ols", "arima"):
        if m in sub:
            ax.plot(sub.index, sub[m], color=COLORS[m], lw=1.2, label=LABELS[m])
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("bp")
    _dates(ax)
    ax.set_title(f"Forecasts vs actual, last {last} origins ({tag})")
    ax.legend(loc="upper left", ncol=3)
    return _save(fig, f"fig10_forecasts_{tag}")


def fig_cumulative(cum, tag):
    """Cumulative loss differentials: above zero and rising = the model is beating the benchmark."""
    fig = Figure(figsize=(10, 7))
    ax1, ax2 = fig.subplots(2, 1, sharex=True)
    for col in cum.columns:
        kind, m = col.split("_", 1)
        if m in cfg.VAR_EXTENSIONS:          # appendix models are kept out of the main figure
            continue
        ax = ax1 if kind == "mean" else ax2
        ax.plot(cum.index, cum[col], color=COLORS.get(m), lw=1.2, label=LABELS.get(m, m))
    ax1.set_title(f"Mean race: cumulative SE(random walk) − SE(model)  ({tag})")
    ax2.set_title(f"Volatility race: cumulative QLIKE(constant var) − QLIKE(model)  ({tag})")
    for ax in (ax1, ax2):
        ax.axhline(0, color="k", lw=0.5)
        ax.legend(loc="upper left", ncol=3)
        _dates(ax)
    return _save(fig, f"fig11_cumulative_loss_{tag}")


def fig_variance(vf, tag, last=500):
    """Forecast volatility (sqrt of variance) against |realised change|."""
    sub = vf.iloc[-last:]
    fig = Figure(figsize=(10, 4))
    ax = fig.subplots()
    ax.plot(sub.index, np.sqrt(sub["proxy"]), color="#cccccc", lw=0.6, label="|Actual change|")
    for m in ("garch", "ewma", "const_var"):
        if m in sub:
            ax.plot(sub.index, np.sqrt(sub[m]), color=COLORS[m], lw=1.2, label=LABELS[m])
    ax.set_ylabel("bp")
    _dates(ax)
    ax.set_title(f"Volatility forecasts vs realised, last {last} origins ({tag})")
    ax.legend(loc="upper left", ncol=4)
    return _save(fig, f"fig12_volatility_{tag}")


def fig_betas(betas, tag):
    """OLS coefficient paths over the evaluation window (stability)."""
    cols = [c for c in betas.columns if c != "const"]
    fig = Figure(figsize=(10, 7))
    axes = fig.subplots(3, 2, sharex=True).ravel()
    for ax, c in zip(axes, cols):
        ax.plot(betas.index, betas[c], color=COLORS["ols"], lw=1)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(c, fontsize=10)
        _dates(ax)
    fig.suptitle(f"OLS coefficients re-estimated at each origin ({tag})")
    return _save(fig, f"fig13_ols_betas_{tag}")


def fig_window_sensitivity(table):
    """Robustness: OLS Theil U and GARCH QLIKE gain by rolling window length."""
    fig = Figure(figsize=(9, 3.5))
    ax1, ax2 = fig.subplots(1, 2)
    w = table.index.astype(str)
    ax1.bar(w, table["OLS Theil U"], color=COLORS["ols"])
    ax1.axhline(1, color="k", lw=0.8)
    ax1.set_ylim(0.8, 1.02)
    ax1.set_title("OLS RMSE ratio vs random walk")
    ax1.set_xlabel("Rolling window (days)")
    ax2.bar(w, -table["GARCH QLIKE diff"], color=COLORS["garch"])
    ax2.set_title("GARCH QLIKE gain vs constant variance")
    ax2.set_xlabel("Rolling window (days)")
    return _save(fig, "fig14_window_sensitivity")
