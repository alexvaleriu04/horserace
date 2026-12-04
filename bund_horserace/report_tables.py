"""STEP 12 - formatted report tables and figures.

Reads the CSV files written by steps 1-10 (outputs/*.csv) and the PNGs in outputs/figures/,
and writes:
    outputs/results_book.xlsx   - one formatted sheet per report table, plus a contents sheet
    outputs/report_tables.docx  - the same tables as Word tables, followed by all figures with captions

Nothing here estimates anything: it only formats saved results, so it can also be run on its own
(`python report_tables.py`) after a full `reproduce.py` run.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config as cfg

DASH = "–"


def _out():
    """Current run's output folder (reproduce.py --out re-points cfg.OUTPUT_DIR)."""
    return cfg.OUTPUT_DIR


def run_info():
    """Sample dates and sizes of this run, written by reproduce.py step 1."""
    import json
    from datetime import date
    info = json.loads((_out() / "run_info.json").read_text())
    for k in ("sample_start", "sample_end", "est_start", "est_end", "eval_start", "eval_end"):
        d = date.fromisoformat(info[k])
        info[k + "_txt"] = f"{d.day} {d.strftime('%B %Y')}"
    return info

VAR_LABELS = {
    "dy_bp": "Δy (Bund 10y change, bp)", "x1_d_ust10": "x1 ΔUS 10y (bp)", "x2_d_bund2y": "x2 ΔBund 2y (bp)",
    "x3_d_spread": "x3 ΔEuro spread (bp)", "x4_d_vix": "x4 ΔVIX", "x5_dln_brent": "x5 Brent return (%)",
    "x6_ecb_meeting": "ECB decision day", "x6_ecb_dayafter": "x6 Day after ECB decision",
    "dy_lag1": "Δy(t−1) own lag", "const": "Constant",
    "y10 (level)": "y10 level (%)",
}
MODEL_LABELS = {
    "rw": "Random walk", "ols": "OLS", "ols_arx": "OLS + own lag", "arima": "ARIMA (BIC)",
    "arma11": "ARMA(1,1)", "arima_garch": "ARIMA-GARCH", "const_var": "Constant variance",
    "ewma": "EWMA (λ = 0.94)", "garch": "GARCH(1,1)-t", "garch_x": "GARCH-X (ECB)",
}
RUNS = [("rolling", 1), ("recursive", 1), ("rolling", 5), ("recursive", 5)]
STARS_NOTE = "*** p < 0.01, ** p < 0.05, * p < 0.10."
DM_NOTE = ("DM: Diebold–Mariano test, S = mean(d)/√(LRV/P) ~ N(0,1), two-sided, with Newey–West long-run variance "
           "and bandwidth h − 1 (Lecture 12, slides 27–28)")


@dataclass
class Table:
    number: int
    title: str
    data: pd.DataFrame                  # all cells already formatted as strings
    note: str = ""
    bold: pd.DataFrame | None = None    # same shape as data, True = bold cell
    sheet: str = ""
    bold_rows: list = field(default_factory=list)   # e.g. panel headers


# ---------------------------------------------------------------- formatting helpers
def num(x, d=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return DASH
    return f"{x:,.{d}f}"


def pval(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return DASH
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def stars(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return ""
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def read(name, **kw):
    return pd.read_csv(_out() / f"{name}.csv", **kw)


def _run_label(scheme, h):
    return f"{scheme.capitalize()}, h={h}"


# ---------------------------------------------------------------- tables
def t_descriptives(n):
    d = read("s2_descriptives", index_col=0)
    rows = []
    for v, r in d.iterrows():
        rows.append([VAR_LABELS.get(v, v), num(r["mean"]), num(r["sd"]), num(r["min"], 2), num(r["max"], 2),
                     num(r["skew"], 2), num(r["ex_kurt"], 2), pval(r["JB_p"]), f"{100 * r['share_zero']:.1f}"])
    df = pd.DataFrame(rows, columns=["Variable", "Mean", "SD", "Min", "Max", "Skew", "Excess kurtosis",
                                     "Jarque–Bera p", "% zero"])
    ri = run_info()
    return Table(n, "Descriptive statistics, estimation window", df,
                 f"Estimation window: {ri['est_start_txt']} to {ri['est_end_txt']} ({ri['n_est']:,} Bund trading days). "
                 "Changes in basis points; Δy is the noon-to-noon change (Bundesbank reference prices are fixed around noon). "
                 "'% zero' is the share of days with no change; Bund yields are published to two decimals, "
                 "so Δy is in whole basis points.")


def t_unit_root(n):
    d = read("s3_unit_root", index_col=0)
    rows = [[VAR_LABELS.get(v, v), num(r["ADF"], 2), pval(r["ADF_p"]), num(r["KPSS"], 3),
             ("≤0.010" if r["KPSS_p"] <= 0.01 else "≥0.100" if r["KPSS_p"] >= 0.1 else pval(r["KPSS_p"])),
             r["verdict"]] for v, r in d.iterrows()]
    df = pd.DataFrame(rows, columns=["Series", "ADF stat.", "ADF p", "KPSS stat.", "KPSS p", "Verdict"])
    return Table(n, "Unit root and stationarity tests", df,
                 "ADF: H0 unit root (lag length by AIC, constant). KPSS: H0 level stationarity (KPSS p-values are "
                 "bounded by the tabulated range 0.01–0.10). 'Mixed' = both tests reject; for Δy and x2 this "
                 "reflects shifts in variance (e.g. the lower-bound period) rather than a unit root, as the ADF "
                 "statistics are far beyond the critical values.")


def t_collinearity(n):
    corr = read("s4_correlations", index_col=0)
    vif = read("s4_vif", index_col=0)
    names = list(corr.index)
    rows = []
    for i, v in enumerate(names):
        rows.append([VAR_LABELS.get(v, v)] + [num(corr.iloc[i, j], 2) if j <= i else "" for j in range(len(names))]
                    + [num(vif.loc[v, "VIF"], 2)])
    df = pd.DataFrame(rows, columns=["Variable"] + [f"x{j + 1}" for j in range(len(names))] + ["VIF"])
    cond = vif["condition_number"].iloc[0]
    return Table(n, "Regressor correlations and variance inflation factors", df,
                 f"Estimation window. Condition number of the standardised regressor matrix: {cond:.2f} "
                 "(values above 30 indicate harmful collinearity).")


def t_ols(n):
    specs = {"OLS": ("s5_ols_coefficients", "s5_ols_diagnostics"),
             "OLS + own lag": ("s5_ols_arx_coefficients", "s5_ols_arx_diagnostics")}
    coefs = {k: read(c, index_col=0) for k, (c, _) in specs.items()}
    diags = {k: read(d, index_col=0)["value"] for k, (_, d) in specs.items()}
    order = list(coefs["OLS + own lag"].index)
    rows = []
    for reg in order:
        row_c, row_z = [VAR_LABELS.get(reg, reg)], [""]
        for k in specs:
            c = coefs[k]
            if reg in c.index:
                row_c.append(num(c.loc[reg, "coef"]) + stars(c.loc[reg, "p"]))
                row_z.append(f"({num(c.loc[reg, 'z'], 2)})")
            else:
                row_c.append("")
                row_z.append("")
        rows += [row_c, row_z]
    diag_rows = [("R²", "R2", 3), ("Adjusted R²", "adj_R2", 3), ("Observations", "n obs", 0),
                 ("Breusch–Godfrey(5) p", "Breusch-Godfrey(5) p", None), ("Breusch–Pagan p", "Breusch-Pagan p", None),
                 ("Jarque–Bera p", "Jarque-Bera p", None), ("RESET p", "RESET p", None),
                 ("Ljung–Box(10) p", "Ljung-Box(10) p", None), ("ARCH-LM(5) p", "ARCH-LM(5) p on resid", None)]
    for label, key, d in diag_rows:
        rows.append([label] + [(num(diags[k][key], d) if d is not None else pval(diags[k][key])) for k in specs])
    df = pd.DataFrame(rows, columns=["", *specs])
    return Table(n, "OLS estimates, estimation window (dependent variable: Δy, bp)", df,
                 "HAC (Newey–West, 5 lags) z-statistics in parentheses. " + STARS_NOTE +
                 " All regressors are dated at the forecast origin (known at 07:00 on day t).")


def t_arima(n):
    grid = read("s6_arima_bic_grid").sort_values("BIC").reset_index(drop=True)
    grid["ΔBIC"] = grid["BIC"] - grid["BIC"].min()
    df = pd.DataFrame({"p": grid["p"].astype(int).astype(str), "q": grid["q"].astype(int).astype(str),
                       "AIC": grid["AIC"].map(lambda x: num(x, 1)), "BIC": grid["BIC"].map(lambda x: num(x, 1)),
                       "ΔBIC": grid["ΔBIC"].map(lambda x: num(x, 1))})
    bold = pd.DataFrame(False, index=df.index, columns=df.columns)
    bold.iloc[0] = True
    lb = read("s6_arima_ljungbox", index_col=0)
    lb11 = read("s6_arma11_ljungbox", index_col=0)
    a11 = read("s6_arma11_params", index_col=0)
    note = (f"ARMA(p,q) with constant on Δy (= ARIMA(p,1,q) on the yield), estimation window; selected model in bold. "
            f"Ljung–Box p-values for the selected model at lags 5/10/20: "
            f"{'/'.join(pval(x) for x in lb['lb_pvalue'])}. Sensitivity model ARMA(1,1): "
            f"AR = {num(a11.loc['ar.L1', 'coef'])}, MA = {num(a11.loc['ma.L1', 'coef'])} (near-cancelling roots, "
            f"i.e. close to white noise); Ljung–Box p at lags 5/10/20: {'/'.join(pval(x) for x in lb11['lb_pvalue'])}.")
    return Table(n, "ARIMA order selection by BIC", df, note, bold)


def t_garch_selection(n):
    g = read("s7_garch_bic").sort_values("BIC").reset_index(drop=True)
    lm = read("s7_arch_lm", index_col=0)
    df = pd.DataFrame({"Model": g["model"], "Log-likelihood": g["loglik"].map(lambda x: num(x, 1)),
                       "AIC": g["AIC"].map(lambda x: num(x, 1)), "BIC": g["BIC"].map(lambda x: num(x, 1))})
    bold = pd.DataFrame(False, index=df.index, columns=df.columns)
    bold.iloc[0] = True
    note = (f"Constant mean, estimation window; selected model in bold. Engle ARCH-LM test on demeaned Δy: "
            f"LM(5) = {num(lm.iloc[0]['LM'], 1)} (p {pval(lm.iloc[0]['LM_p'])}), "
            f"LM(10) = {num(lm.iloc[1]['LM'], 1)} (p {pval(lm.iloc[1]['LM_p'])}). N = normal, t = Student-t errors.")
    return Table(n, "Volatility model selection", df, note, bold)


def _param_rows(tables, labels):
    rows = []
    for p, lab in labels.items():
        rc, rs = [lab], [""]
        for t in tables:
            if p in t.index:
                rc.append(num(t.loc[p, "coef"], 4) + stars(t.loc[p, "p"]))
                rs.append(f"({num(t.loc[p, 'se'], 4)})")
            else:
                rc.append("")
                rs.append("")
        rows += [rc, rs]
    return rows


PARAM_LABELS = {"mu": "μ (mean)", "omega": "ω", "alpha": "α (ARCH)", "beta": "β (GARCH)",
                "delta": "δ (day after ECB)", "nu": "ν (t d.o.f.)"}


def t_garch_params(n):
    g = read("s7_garch_params", index_col=0).rename(index={"alpha[1]": "alpha", "beta[1]": "beta"})
    gd = read("s7_garch_diagnostics", index_col=0)["p-value"]
    labels = {k: v for k, v in PARAM_LABELS.items() if k != "delta"}
    rows = _param_rows([g], labels)
    rows.append(["α + β", num(g.loc["alpha", "coef"] + g.loc["beta", "coef"], 4)])
    df = pd.DataFrame(rows, columns=["", "GARCH(1,1)-t"])
    note = ("Estimated with the arch package; standard errors in parentheses. " + STARS_NOTE +
            f" Standardised-residual diagnostics: Ljung–Box(10) p on z = {pval(gd.iloc[0])}, on z² = {pval(gd.iloc[1])}; "
            f"ARCH-LM(5) p = {pval(gd.iloc[2])}.")
    return Table(n, "GARCH(1,1)-t estimates, estimation window", df, note)


def t_garchx_params(n):
    g = read("s7_garch_params", index_col=0).rename(index={"alpha[1]": "alpha", "beta[1]": "beta"})
    x = read("s7_garchx_params", index_col=0)
    lr = read("s7_garchx_lr_test", index_col=0)["value"]
    rows = _param_rows([g, x], PARAM_LABELS)
    rows.append(["Log-likelihood", num(lr["loglik GARCH (delta=0)"], 1), num(lr["loglik GARCH-X"], 1)])
    rows.append(["LR test δ = 0 (p)", "", f"{num(lr['LR'], 2)} ({pval(lr['LR p (chi2, 1 df)'])})"])
    df = pd.DataFrame(rows, columns=["", "GARCH(1,1)-t", "GARCH(1,1)-t-X"])
    note = ("Extension beyond the course models: GARCH-X adds δ·D_t to the variance equation, where D_t = 1 on the Bund day "
            "after a scheduled ECB decision (Bundesbank prices are fixed around noon, before the 13:45/14:15 CET announcement; "
            "the calendar is published in advance). Estimated estimated by our own maximum-likelihood code; standard errors from the inverse numerical "
            "Hessian. LR = 2(ℓ_X − ℓ_GARCH) ~ χ²(1). Log-likelihoods both from our own code so the test compares like with like. "
            + STARS_NOTE)
    return Table(n, "Appendix – GARCH-X extension: estimates and likelihood-ratio test", df, note)


def t_garchx_oos(n):
    rows = []
    for scheme, h in RUNS:
        s = read(f"scoreboard_var_{scheme}_h{h}", index_col=0)
        if "garch_x" not in s.index:
            continue
        rows.append([_run_label(scheme, h), num(s.loc["garch", "QLIKE diff"]), num(s.loc["garch_x", "QLIKE diff"]),
                     pval(s.loc["garch_x", "DM (QLIKE) p"]), pval(s.loc["garch_x vs garch", "DM (QLIKE) p"])])
    df = pd.DataFrame(rows, columns=["Run", "GARCH QLIKE diff.", "GARCH-X QLIKE diff.", "GARCH-X vs const. DM p",
                                     "GARCH-X vs GARCH DM p"])
    return Table(n, "Appendix – GARCH-X extension: out-of-sample comparison", df,
                 "QLIKE differences relative to the constant-variance benchmark (negative = better). " + DM_NOTE +
                 ". GARCH-X never improves significantly on GARCH, so it is not part of the main volatility race.")


def t_mean_race(n, h):
    rows, bold_flags = [], []
    for scheme in ("rolling", "recursive"):
        s = read(f"scoreboard_mean_{scheme}_h{h}", index_col=0)
        models = [m for m in ("rw", *cfg.MEAN_MODELS) if m in s.index]
        best = s.loc[[m for m in models if m != "rw"], "RMSE ratio (Theil U)"].idxmin()
        for m in models:
            r = s.loc[m]
            rows.append([scheme.capitalize(), MODEL_LABELS[m], num(r["RMSE"]), num(r["RMSE ratio (Theil U)"]),
                         num(r["MAE ratio"]), pval(r.get("DM (SE) p")), pval(r.get("CW p (1-sided)")),
                         pval(r.get("MZ p"))])
            bold_flags.append(m == best)
    cols = ["Window", "Model", "RMSE", "Theil U", "MAE ratio", "DM p", "CW p", "MZ p"]
    df = pd.DataFrame(rows, columns=cols)
    bold = pd.DataFrame([[f] * len(cols) for f in bold_flags], columns=cols)
    pairs = []
    for scheme in ("rolling", "recursive"):
        s = read(f"scoreboard_mean_{scheme}_h{h}", index_col=0)
        for a, b in cfg.MEAN_PAIRS:
            key = f"{a} vs {b}"
            if key in s.index:
                pairs.append(f"{MODEL_LABELS[a]} vs {MODEL_LABELS[b]} ({scheme}): DM = "
                             f"{num(s.loc[key, 'DM (SE) vs RW'], 2)}, p {pval(s.loc[key, 'DM (SE) p'])}")
    unit = "daily change" if h == 1 else "cumulative 5-day change"
    ri = run_info()
    note = (f"Out-of-sample forecasts of the {unit} (bp), {ri['eval_start_txt']} – {ri['eval_end_txt']} ({ri['n_eval']:,} origins); "
            f"rolling window {ri['roll_window']:,} days ({ri['roll_window_share_T']}T). "
            "Theil U = RMSE / RMSE of the random walk (below 1 = beats the benchmark); MAE ratio likewise. "
            + DM_NOTE + f", on squared-error loss vs the random walk (h − 1 = {h - 1} lags). "
            "CW: Clark–West test for nested models, one-sided. MZ: Mincer–Zarnowitz Wald test of α = 0, β = 1 "
            "(not reported for near-constant forecasts). Best model per window in bold. Head-to-head: "
            + "; ".join(pairs) + ".")
    return Table(n, f"Mean race: out-of-sample accuracy, h = {h}", df, note, bold)


def t_var_race(n):
    rows, bold_flags = [], []
    for scheme, h in RUNS:
        s = read(f"scoreboard_var_{scheme}_h{h}", index_col=0)
        models = [m for m in ("const_var", *cfg.VAR_MODELS) if m in s.index]     # extensions go in the appendix
        best = s.loc[[m for m in models if m != "const_var"], "QLIKE diff"].idxmin()
        for m in models:
            r = s.loc[m]
            rows.append([str(h), scheme.capitalize(), MODEL_LABELS[m], num(r["RMSE (var)"], 1), num(r["RMSE ratio"]),
                         num(r["QLIKE"]), num(r["QLIKE diff"]), pval(r.get("DM (SE) p")), pval(r.get("DM (QLIKE) p"))])
            bold_flags.append(m == best)
    cols = ["h", "Window", "Model", "RMSE (var.)", "RMSE ratio", "QLIKE", "QLIKE diff.", "DM p (SE)", "DM p (QLIKE)"]
    df = pd.DataFrame(rows, columns=cols)
    bold = pd.DataFrame([[f] * len(cols) for f in bold_flags], columns=cols)
    ge = []
    for scheme, h in RUNS:
        s = read(f"scoreboard_var_{scheme}_h{h}", index_col=0)
        if "garch vs ewma" in s.index:
            ge.append(f"{_run_label(scheme, h)}: DM = {num(s.loc['garch vs ewma', 'DM (QLIKE)'], 2)}, "
                      f"p {pval(s.loc['garch vs ewma', 'DM (QLIKE) p'])}")
    note = ("Variance forecasts of the h-day change; realised proxy = squared change. Benchmark = constant variance over "
            "the estimation window (Lecture 11). EWMA: σ²ₜ = λσ²ₜ₋₁ + (1 − λ)Δy²ₜ₋₁, λ = 0.94 (RiskMetrics, Lecture 11). "
            "QLIKE = ln σ̂² + proxy/σ̂² (Patton, 2011); 'QLIKE diff.' = model minus benchmark (negative = better). "
            + DM_NOTE + ", vs the benchmark. Best model per block in bold. GARCH vs EWMA (DM on QLIKE, negative = GARCH "
            "better): " + "; ".join(ge) + ".")
    return Table(n, "Volatility race: out-of-sample accuracy", df, note, bold)


def t_direction(n):
    models = ("ols", "ols_arx", "arma11", "arima_garch")
    rows = []
    for m in models:
        row = [MODEL_LABELS[m]]
        for scheme, h in RUNS:
            s = read(f"scoreboard_mean_{scheme}_h{h}", index_col=0)
            hr, p = s.loc[m, "Hit rate"], s.loc[m, "PT p (1-sided)"]
            row.append(f"{100 * hr:.1f}% ({pval(p)})")
        rows.append(row)
    df = pd.DataFrame(rows, columns=["Model"] + [_run_label(s, h) for s, h in RUNS])
    return Table(n, "Directional accuracy", df,
                 "Hit rate = share of days on which the forecast has the same sign as the realised change (days with a "
                 "zero change excluded). Pesaran–Timmermann (1992) one-sided p-value in parentheses (H0: no directional "
                 "ability). ARIMA (BIC) is omitted because its forecast is a constant and has no sign variation.")


def t_release_days(n):
    rows = []
    for scheme in ("rolling", "recursive"):
        r = read(f"release_days_{scheme}_h1", index_col=0)
        for days, v in r.iterrows():
            rows.append([scheme.capitalize(), days, str(int(v["n days"])), num(v["RMSE rw"]), num(v["RMSE ols"]),
                         num(v["RMSE ols_arx"]), num(v["QLIKE const_var"]), num(v["QLIKE garch"]),
                         num(v["QLIKE ewma"])])
    df = pd.DataFrame(rows, columns=["Window", "Days", "N", "RMSE RW", "RMSE OLS", "RMSE OLS+lag",
                                     "QLIKE const.", "QLIKE GARCH", "QLIKE EWMA"])
    n_ecb = df.loc[df["Days"].str.startswith("day after"), "N"].iloc[0] if len(df) else DASH
    return Table(n, "Forecast losses on the day after ECB decisions vs other days (h = 1)", df,
                 "Evaluation window. 'Day after ECB decision' = the Bund trading day after a scheduled monetary policy "
                 "decision, when the announcement first enters the noon-fixed Bundesbank yield. With only "
                 f"{n_ecb} such days the comparison is descriptive; no formal test is reported.")


def t_window(n):
    w = read("s10_window_sensitivity", index_col=0)
    rows = [[f"{int(i):,}", num(r["OLS Theil U"]), pval(r["OLS CW p"]), num(r["OLS own-lag Theil U"]),
             num(r["GARCH QLIKE diff"]), pval(r["GARCH DM p"])] for i, r in w.iterrows()]
    dmv = read("s10_dm_variants", index_col=0)
    df = pd.DataFrame(rows, columns=["Rolling window (days)", "OLS Theil U", "OLS CW p", "OLS + lag Theil U",
                                     "GARCH QLIKE diff.", "GARCH DM p"])
    return Table(n, "Robustness: rolling window length (h = 1)", df,
                 f"The main design uses {run_info()['roll_window']:,} days ({run_info()['roll_window_share_T']}T; course rule of "
                 "thumb 0.5T–0.75T, Lecture 12). Other lengths "
                 "are reported for robustness only and were not used to choose the window. DM variant check (OLS vs random "
                 f"walk): course N(0,1) version S = {num(dmv.iloc[0]['DM OLS vs RW'], 2)} (p {pval(dmv.iloc[0]['p'])}); "
                 f"with the Harvey–Leybourne–Newbold correction and t(P−1): {num(dmv.iloc[1]['DM OLS vs RW'], 2)} "
                 f"(p {pval(dmv.iloc[1]['p'])}).")


def build_tables():
    builders = [(1, t_descriptives), (2, t_unit_root), (3, t_collinearity), (4, t_ols), (5, t_arima),
                (6, t_garch_selection), (7, t_garch_params), (8, lambda k: t_mean_race(k, 1)),
                (9, lambda k: t_mean_race(k, 5)), (10, t_var_race), (11, t_direction), (12, t_release_days),
                (13, t_window)]
    if "garch_x" in cfg.VAR_EXTENSIONS:                      # appendix tables
        builders += [("A1", t_garchx_params), ("A2", t_garchx_oos)]
    tables = []
    for i, b in builders:
        try:
            t = b(i)
        except FileNotFoundError as e:          # e.g. after a --quick run some inputs do not exist
            print(f"  Table {i} skipped (missing {e.filename}) - run the full reproduce.py")
            continue
        t.sheet = f"Table {t.number}"
        tables.append(t)
    return tables


# ---------------------------------------------------------------- figures and captions
FIGURES = [
    ("fig01_level_and_changes", "The German 10-year Bund yield (top) and its daily change in basis points (bottom). "
     "Shaded: evaluation window. Volatility clustering is visible in the bottom panel."),
    ("fig02_distribution", "Distribution of daily Bund yield changes (estimation window): histogram against the normal "
     "density, and normal QQ plot. Both show fat tails."),
    ("fig03_acf", "Autocorrelation of Δy (left: no linear dependence) and of Δy² (right: strong ARCH effects). "
     "Dashed lines: ±1.96/√T."),
    ("fig04_spillover_scatter", "Bund 10y change against the overnight US 10y change (x1), estimation window, "
     "with OLS line."),
    ("fig10_forecasts_rolling_h1", "Out-of-sample forecasts against realised changes, last 250 origins "
     "(rolling window, h = 1)."),
    ("fig11_cumulative_loss_rolling_h1", "Cumulative loss differentials against the benchmark (rolling window, h = 1). "
     "A rising line means the model is out-performing the benchmark."),
    ("fig12_volatility_rolling_h1", "Volatility forecasts (square root of forecast variance) against absolute realised "
     "changes, last 500 origins (rolling window, h = 1)."),
    ("fig13_ols_betas_rolling_h1", "OLS coefficients re-estimated at each forecast origin (rolling window, h = 1)."),
    ("fig14_window_sensitivity", "Robustness to the rolling window length: OLS RMSE ratio and GARCH QLIKE gain."),
    # appendix
    ("fig11_cumulative_loss_recursive_h1", "Appendix: cumulative loss differentials, recursive window, h = 1."),
    ("fig11_cumulative_loss_rolling_h5", "Appendix: cumulative loss differentials, rolling window, h = 5."),
    ("fig11_cumulative_loss_recursive_h5", "Appendix: cumulative loss differentials, recursive window, h = 5."),
    ("fig10_forecasts_recursive_h1", "Appendix: forecasts vs realised, recursive window, h = 1."),
    ("fig10_forecasts_rolling_h5", "Appendix: forecasts vs realised 5-day changes, rolling window, h = 5."),
    ("fig10_forecasts_recursive_h5", "Appendix: forecasts vs realised 5-day changes, recursive window, h = 5."),
    ("fig12_volatility_recursive_h1", "Appendix: volatility forecasts, recursive window, h = 1."),
    ("fig12_volatility_rolling_h5", "Appendix: volatility forecasts, rolling window, h = 5."),
    ("fig12_volatility_recursive_h5", "Appendix: volatility forecasts, recursive window, h = 5."),
    ("fig13_ols_betas_recursive_h1", "Appendix: OLS coefficient paths, recursive window, h = 1."),
]


def available_figures():
    return [(k, f, c) for k, (f, c) in enumerate(
        [(f, c) for f, c in FIGURES if (cfg.FIG_DIR / f"{f}.png").exists()], start=1)]


# ---------------------------------------------------------------- Excel writer
def write_excel(tables, path):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    thin, thick = Side(style="thin"), Side(style="medium")
    wb = Workbook()
    ws = wb.active
    ws.title = "Contents"
    ws["A1"] = "Bund Forecasting Horserace – report tables and figures"
    ws["A1"].font = Font(bold=True, size=14)
    ws["A2"] = "Generated by reproduce.py (step 12). Do not edit by hand: rerun the script instead."
    ws["A2"].font = Font(italic=True, color="666666")
    r = 4
    for t in tables:
        ws.cell(r, 1, t.sheet).font = Font(bold=True)
        ws.cell(r, 2, t.title)
        r += 1
    r += 1
    for k, f, c in available_figures():
        ws.cell(r, 1, f"Figure {k}").font = Font(bold=True)
        ws.cell(r, 2, f"{f}.png – {c}")
        r += 1
    ws.column_dimensions["A"].width = 12
    ws.column_dimensions["B"].width = 110

    for t in tables:
        ws = wb.create_sheet(t.sheet)
        ncol = t.data.shape[1]
        ws.cell(1, 1, f"Table {t.number}. {t.title}").font = Font(bold=True, size=12)
        for j, col in enumerate(t.data.columns, start=1):
            c = ws.cell(3, j, col)
            c.font = Font(bold=True)
            c.fill = PatternFill("solid", fgColor="F2F2F2")
            c.border = Border(top=thick, bottom=thin)
            c.alignment = Alignment(horizontal="center" if j > 1 else "left", wrap_text=True, vertical="center")
        for i, (_, row) in enumerate(t.data.iterrows()):
            for j, val in enumerate(row, start=1):
                c = ws.cell(4 + i, j, val)
                c.alignment = Alignment(horizontal="center" if j > 1 else "left")
                if t.bold is not None and bool(t.bold.iloc[i, j - 1]):
                    c.font = Font(bold=True)
                if i == len(t.data) - 1:
                    c.border = Border(bottom=thick)
        note_row = 4 + len(t.data) + 1
        ws.cell(note_row, 1, "Note: " + t.note).font = Font(italic=True, size=9)
        ws.merge_cells(start_row=note_row, start_column=1, end_row=note_row, end_column=max(ncol, 6))
        ws.cell(note_row, 1).alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[note_row].height = 15 * max(2, len(t.note) // 110 + 1)
        for j, col in enumerate(t.data.columns, start=1):
            width = max([len(str(col))] + [len(str(v)) for v in t.data.iloc[:, j - 1]]) + 2
            ws.column_dimensions[get_column_letter(j)].width = min(max(width, 8), 40)
        ws.freeze_panes = "B4"
    wb.save(path)


# ---------------------------------------------------------------- Word writer
def _set_cell_border(cell, **edges):
    """edges: top/bottom = (size_in_eighths_pt). Booktabs-style horizontal rules."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    tcPr = cell._tc.get_or_add_tcPr()
    borders = tcPr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tcPr.append(borders)
    for edge, size in edges.items():
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), str(size))
        el.set(qn("w:color"), "000000")
        borders.append(el)


def _column_widths(data, total_cm):
    """Share the page width in proportion to the longest entry in each column (bounded)."""
    lengths = []
    for j, col in enumerate(data.columns):
        longest = max([len(str(v)) for v in data.iloc[:, j]] + [min(len(str(col)), 12)])
        lengths.append(min(max(longest, 7), 24))      # numbers need ~7 characters; labels capped
    scale = total_cm / sum(lengths)
    return [x * scale for x in lengths]


def write_docx(tables, path):
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Cm, Pt

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)          # A4
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Cm(2.0))
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10)

    doc.add_heading("Bund Forecasting Horserace – report tables and figures", level=1)
    p = doc.add_paragraph("Generated by reproduce.py (step 12). Copy tables and figures into the report; "
                          "rerun the script rather than editing numbers by hand.")
    p.runs[0].italic = True

    for t in tables:
        cap = doc.add_paragraph()
        run = cap.add_run(f"Table {t.number}. ")
        run.bold = True
        cap.add_run(t.title).bold = True
        cap.paragraph_format.keep_with_next = True
        cap.paragraph_format.space_before = Pt(12)

        nrow, ncol = t.data.shape
        tab = doc.add_table(rows=nrow + 1, cols=ncol)
        tab.alignment = WD_TABLE_ALIGNMENT.CENTER
        tab.autofit = False
        widths = _column_widths(t.data, total_cm=17.0)
        for j, col_obj in enumerate(tab.columns):        # grid widths (Word and LibreOffice both read these)
            col_obj.width = Cm(widths[j])
        for j, col in enumerate(t.data.columns):
            c = tab.cell(0, j)
            c.text = str(col)
            para = c.paragraphs[0]
            para.runs[0].bold = True
            para.runs[0].font.size = Pt(8.5)
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER if j else WD_ALIGN_PARAGRAPH.LEFT
            _set_cell_border(c, top=12, bottom=6)
            c.width = Cm(widths[j])
            para.paragraph_format.keep_with_next = True
        for i in range(nrow):
            for j in range(ncol):
                c = tab.cell(i + 1, j)
                c.text = str(t.data.iloc[i, j])
                para = c.paragraphs[0]
                para.alignment = WD_ALIGN_PARAGRAPH.CENTER if j else WD_ALIGN_PARAGRAPH.LEFT
                para.paragraph_format.space_after = Pt(0)
                run = para.runs[0] if para.runs else para.add_run("")
                run.font.size = Pt(8.5)
                c.width = Cm(widths[j])
                para.paragraph_format.keep_with_next = i < nrow - 1     # keep the table on one page
                if t.bold is not None and bool(t.bold.iloc[i, j]):
                    run.bold = True
                if i == nrow - 1:
                    _set_cell_border(c, bottom=12)
        note = doc.add_paragraph()
        r = note.add_run("Note: " + t.note)
        r.italic = True
        r.font.size = Pt(8)

    doc.add_page_break()
    doc.add_heading("Figures", level=1)
    for k, f, c in available_figures():
        if c.startswith("Appendix") and not getattr(write_docx, "_appendix_started", False):
            doc.add_page_break()
            doc.add_heading("Appendix figures", level=2)
            write_docx._appendix_started = True
        doc.add_picture(str(cfg.FIG_DIR / f"{f}.png"), width=Cm(16.5))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap = doc.add_paragraph()
        cap.add_run(f"Figure {k}. ").bold = True
        cap.add_run(c.replace("Appendix: ", ""))
        cap.runs[-1].font.size = Pt(9)
    write_docx._appendix_started = False
    doc.save(path)


# ---------------------------------------------------------------- entry point
def build(out_dir=None):
    out_dir = out_dir or _out()
    tables = build_tables()
    write_excel(tables, out_dir / "results_book.xlsx")
    write_docx(tables, out_dir / "report_tables.docx")
    print(f"  {len(tables)} tables and {len(available_figures())} figures -> results_book.xlsx, report_tables.docx")
    return tables


if __name__ == "__main__":
    build()
