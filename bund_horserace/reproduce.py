"""Reproduce every number and figure in the app and the report.

    python reproduce.py                  # full run (~5 min)
    python reproduce.py --quick          # rolling window, h = 1 only, no robustness step (~1 min)
    python reproduce.py --eval-share 0.3 --window 1000
    python reproduce.py --eval-share 0.2 --out outputs/eval20   # one folder per run (used by the app)

Output folders: a run only ever clears and writes its own folder. The default full run writes to
outputs/; --quick writes to outputs/quick/ so it never overwrites the full results.

The script runs in numbered steps, in the order of the report:

    STEP 1   Data, sample split and timing check
    STEP 2   Descriptive statistics and stylised facts        (+ figures 1-4)
    STEP 3   Stationarity: ADF and KPSS
    STEP 4   Collinearity: correlations, VIF, condition number
    STEP 5   OLS in-sample: main model and own-lag variant, diagnostics
    STEP 6   ARIMA: order by BIC, ARMA(1,1) sensitivity, Ljung-Box
    STEP 7   Volatility: ARCH-LM, GARCH selection by BIC, GARCH-X with ECB dummy
    STEP 8   Out-of-sample forecasts and evaluation, for each window scheme and horizon
    STEP 9   Forecast figures (forecasts, cumulative losses, volatility, coefficients)
    STEP 10  Robustness: rolling window length
    STEP 11  Summary table and Excel workbook (raw results store)
    STEP 12  Formatted report tables (results_book.xlsx, report_tables.docx) and figure captions

Everything chosen in steps 2-7 uses the ESTIMATION window only and is frozen before step 8.
Outputs go to outputs/ (CSV + all_results.xlsx) and outputs/figures/ (PNG).
"""
import argparse
import glob
import json
import os
import time
from pathlib import Path

import pandas as pd

import config as cfg
import diagnostics as dg
import evaluation as ev
import figures as fg
import garchx
import report_tables
from data_io import check_timing, load_data, split_point
from forecasting import mean_forecasts, variance_forecasts

pd.set_option("display.width", 170, "display.max_columns", 25, "display.precision", 4)
OUT = cfg.OUTPUT_DIR                 # re-pointed in main() by --out / --quick


def set_output_dir(folder: Path):
    """Point every module (config, figures, report_tables) at one output folder for this run."""
    global OUT
    OUT = folder
    cfg.OUTPUT_DIR = folder
    cfg.FIG_DIR = folder / "figures"


def step(n, title):
    print(f"\n{'=' * 80}\nSTEP {n}  {title}\n{'=' * 80}")


def save(table, name, index_label="item"):
    """Save a table to outputs/<name>.csv (picked up by the Excel workbook in step 11)."""
    table.to_csv(OUT / f"{name}.csv", index_label=index_label)


# =============================================================================
def step1_data(eval_share, window):
    step(1, "DATA, SAMPLE SPLIT AND TIMING CHECK")
    df = load_data()
    R = split_point(len(df), eval_share)
    if window >= R:
        raise ValueError(f"Rolling window ({window}) must be shorter than the estimation sample ({R}).")
    est = df.iloc[:R]
    print(f"Sample      : {df.index[0].date()} to {df.index[-1].date()}  ({len(df)} days)")
    print(f"Estimation  : {est.index[0].date()} to {est.index[-1].date()}  ({R} days)")
    print(f"Evaluation  : {df.index[R].date()} to {df.index[-1].date()}  ({len(df) - R} origins)")
    info = {"sample_start": str(df.index[0].date()), "sample_end": str(df.index[-1].date()), "n_days": len(df),
            "est_start": str(est.index[0].date()), "est_end": str(est.index[-1].date()), "n_est": R,
            "eval_start": str(df.index[R].date()), "eval_end": str(df.index[-1].date()), "n_eval": len(df) - R,
            "eval_share": eval_share, "roll_window": window, "roll_window_share_T": round(window / len(df), 2)}
    (OUT / "run_info.json").write_text(json.dumps(info, indent=2))
    timing = check_timing(df)
    print("\nTiming check - x2 should correlate with tomorrow's dy (x_t+1), not today's:")
    print(timing)
    save(timing, "s1_timing_check", "variable")
    return df, est, R


def step2_descriptives(df, est, R):
    step(2, "DESCRIPTIVE STATISTICS AND STYLISED FACTS (estimation window)")
    desc = dg.descriptive_stats(est)
    print(desc)
    save(desc, "s2_descriptives", "variable")
    eval_start = df.index[R]
    for path in (fg.fig_level_and_changes(df, eval_start), fg.fig_distribution(est[cfg.TARGET]),
                 fg.fig_acf(est[cfg.TARGET]), fg.fig_spillover(est)):
        print(f"  saved {path.name}")


def step3_stationarity(est):
    step(3, "STATIONARITY: ADF (H0 unit root) AND KPSS (H0 stationary)")
    ur = dg.unit_root_tests(est)
    print(ur)
    save(ur, "s3_unit_root", "series")


def step4_collinearity(est):
    step(4, "COLLINEARITY: CORRELATIONS, VIF, CONDITION NUMBER")
    corr, vif, cond = dg.collinearity(est)
    print(corr.round(2))
    print("\n", vif.round(2), f"\nCondition number (standardised X): {cond:.2f}")
    save(corr, "s4_correlations", "variable")
    save(vif.to_frame().assign(condition_number=cond), "s4_vif", "variable")


def step5_ols(est):
    step(5, "OLS IN-SAMPLE: MAIN MODEL AND OWN-LAG VARIANT (HAC standard errors)")
    results = {}
    for name, cols in (("ols", cfg.X_COLS), ("ols_arx", cfg.X_COLS_ARX)):
        res = dg.fit_ols(est, cols)
        coefs, diag = dg.coef_table(res), dg.ols_diagnostics(res).to_frame("value")
        diag.loc["n obs"] = res.nobs
        print(f"\n--- {name} ---")
        print(coefs)
        print(diag.T)
        save(coefs, f"s5_{name}_coefficients", "regressor")
        save(diag, f"s5_{name}_diagnostics", "test")
        results[name] = res
    return results


def step6_arima(est):
    step(6, "ARIMA: ORDER BY BIC, ARMA(1,1) SENSITIVITY, LJUNG-BOX")
    order, grid, _, lb = dg.select_arima(est[cfg.TARGET])
    print(grid.head(5))
    print(f"\nSelected by BIC: ARMA{order[0], order[2]} on dy  (= ARIMA({order[0]},1,{order[2]}) on the level)")
    print("Ljung-Box on residuals:\n", lb)
    _, sens_params, sens_lb = dg.fit_arima(est[cfg.TARGET], cfg.ARIMA_SENSITIVITY_ORDER)
    print(f"\nSensitivity model ARMA{cfg.ARIMA_SENSITIVITY_ORDER[0], cfg.ARIMA_SENSITIVITY_ORDER[2]}:\n", sens_params)
    grid.to_csv(OUT / "s6_arima_bic_grid.csv", index=False)
    save(lb, "s6_arima_ljungbox", "lag")
    save(sens_params, "s6_arma11_params", "parameter")
    save(sens_lb, "s6_arma11_ljungbox", "lag")
    return order


def step7_volatility(est):
    step(7, "VOLATILITY: ARCH-LM, GARCH SELECTION BY BIC, GARCH-X WITH ECB DUMMY")
    lm = dg.arch_lm(est[cfg.TARGET])
    print(lm)
    name, table, res, diag = dg.select_garch(est[cfg.TARGET])
    print(table)
    print(f"\nSelected: {name}\n", res.params.round(4))
    print(diag)
    gx_table, gx_lr, _ = garchx.insample_table(est[cfg.TARGET].values, est[cfg.ECB].values)
    print("\nGARCH(1,1)-t-X  (sigma2 += delta * ECB_t):\n", gx_table)
    print(gx_lr)
    save(lm, "s7_arch_lm", "test")
    table.to_csv(OUT / "s7_garch_bic.csv", index=False)
    save(pd.DataFrame({"coef": res.params, "se": res.std_err, "p": res.pvalues}), "s7_garch_params", "parameter")
    save(diag.to_frame("p-value"), "s7_garch_diagnostics", "test")
    save(gx_table, "s7_garchx_params", "parameter")
    save(gx_lr.to_frame("value"), "s7_garchx_lr_test", "test")
    return dg.GARCH_CANDIDATES[name]


def step8_out_of_sample(df, R, window, order, g_spec, schemes, horizons):
    step(8, "OUT-OF-SAMPLE FORECASTS AND EVALUATION")
    print("DM test: " + ("HLN-corrected, t(P-1)" if cfg.DM_HLN else "course version, N(0,1)")
          + "; long-run variance: Newey-West, bandwidth h-1")
    var_all = cfg.VAR_MODELS + cfg.VAR_EXTENSIONS
    runs, summary = {}, []
    for scheme in schemes:
        for h in horizons:
            tag = f"{scheme}_h{h}"
            print(f"\n--- {scheme} window, h = {h} ---")
            t0 = time.time()
            fc, betas = mean_forecasts(df, R, h, scheme, window, order)
            vf = variance_forecasts(df, R, h, scheme, window, g_spec, ar_lags=order[0],
                                    include_garch_x="garch_x" in cfg.VAR_EXTENSIONS)
            fc["arima_garch"] = vf.pop("arima_garch_mean")
            print(f"  forecasts done in {time.time() - t0:.0f}s")

            mb = ev.mean_scoreboard(fc, h, cfg.MEAN_MODELS, cfg.MEAN_PAIRS)
            vb = ev.variance_scoreboard(vf, h, var_all, cfg.VAR_PAIRS)
            cum = ev.cumulative_loss_table(fc, vf, cfg.MEAN_MODELS, var_all)
            print("Mean race:\n", mb)
            print("\nVolatility race:\n", vb)
            save(fc, f"forecasts_mean_{tag}", "date")
            save(vf, f"forecasts_var_{tag}", "date")
            save(betas, f"ols_betas_{tag}", "date")
            save(cum, f"cumulative_loss_{tag}", "date")
            save(mb, f"scoreboard_mean_{tag}", "model")
            save(vb, f"scoreboard_var_{tag}", "model")
            if h == 1:
                rd = ev.release_day_breakdown(fc, vf, df[cfg.ECB], cfg.MEAN_MODELS, var_all)
                print("\nECB meeting days vs other days:\n", rd)
                save(rd, f"release_days_{tag}", "days")

            runs[tag] = dict(fc=fc, vf=vf, betas=betas, cum=cum)
            row = {"scheme": scheme, "h": h,
                   "OLS U": mb.loc["ols", "RMSE ratio (Theil U)"],
                   "OLS DM p": mb.loc["ols", "DM (SE) p"],
                   "OLS CW p": mb.loc["ols", "CW p (1-sided)"],
                   "OLS own-lag U": mb.loc["ols_arx", "RMSE ratio (Theil U)"],
                   "ARIMA U": mb.loc["arima", "RMSE ratio (Theil U)"],
                   "ARMA11 U": mb.loc["arma11", "RMSE ratio (Theil U)"],
                   "ARIMA-GARCH U": mb.loc["arima_garch", "RMSE ratio (Theil U)"],
                   "GARCH QLIKE diff": vb.loc["garch", "QLIKE diff"],
                   "GARCH DM p": vb.loc["garch", "DM (QLIKE) p"],
                   "EWMA QLIKE diff": vb.loc["ewma", "QLIKE diff"],
                   "EWMA DM p": vb.loc["ewma", "DM (QLIKE) p"],
                   "GARCH vs EWMA DM p": vb.loc["garch vs ewma", "DM (QLIKE) p"]}
            if "garch_x" in vb.index:
                row["GARCH-X vs GARCH DM p"] = vb.loc["garch_x vs garch", "DM (QLIKE) p"]
            summary.append(row)
    return runs, pd.DataFrame(summary)


def step9_figures(runs):
    step(9, "FORECAST FIGURES")
    for tag, r in runs.items():
        paths = [fg.fig_forecasts(r["fc"], tag), fg.fig_cumulative(r["cum"], tag),
                 fg.fig_variance(r["vf"], tag)]
        if tag.endswith("h1"):
            paths.append(fg.fig_betas(r["betas"], tag))
        for p in paths:
            print(f"  saved {p.name}")


def step10_window_sensitivity(df, R, g_spec, order):
    step(10, "ROBUSTNESS: ROLLING WINDOW LENGTH AND DM VARIANT (h = 1; reported, not used for selection)")
    rows = []
    for w in cfg.WINDOW_SENSITIVITY:
        fc, _ = mean_forecasts(df, R, 1, "rolling", w, order, include_arima=False)
        vf = variance_forecasts(df, R, 1, "rolling", w, g_spec, include_garch_x=False)
        mb = ev.mean_scoreboard(fc, 1, ("ols", "ols_arx"))
        vb = ev.variance_scoreboard(vf, 1, ("garch", "ewma"))
        rows.append({"window": w,
                     "OLS Theil U": mb.loc["ols", "RMSE ratio (Theil U)"],
                     "OLS CW p": mb.loc["ols", "CW p (1-sided)"],
                     "OLS own-lag Theil U": mb.loc["ols_arx", "RMSE ratio (Theil U)"],
                     "GARCH QLIKE diff": vb.loc["garch", "QLIKE diff"],
                     "GARCH DM p": vb.loc["garch", "DM (QLIKE) p"]})
        print(f"  window {w}: done")
    table = pd.DataFrame(rows).set_index("window")
    print(table)
    save(table, "s10_window_sensitivity", "window")
    # DM variant robustness: course N(0,1) version vs HLN-corrected t(P-1), main design
    fc, _ = mean_forecasts(df, R, 1, "rolling", cfg.ROLL_WINDOW, order, include_arima=False)
    se_rw, se_ols = ev.squared_error(fc["actual"], fc["rw"]), ev.squared_error(fc["actual"], fc["ols"])
    dm_rows = []
    for hln in (False, True):
        stat, p = ev.diebold_mariano(se_ols, se_rw, 1, hln=hln)
        dm_rows.append({"variant": "HLN, t(P-1)" if hln else "course, N(0,1)", "DM OLS vs RW": stat, "p": p})
    dm_table = pd.DataFrame(dm_rows).set_index("variant")
    print("\nDM variants (OLS vs random walk, rolling, h = 1):\n", dm_table)
    save(dm_table, "s10_dm_variants", "variant")
    print(f"  saved {fg.fig_window_sensitivity(table).name}")


def step11_summary(summary):
    step(11, "SUMMARY AND EXCEL WORKBOOK")
    print(summary.to_string(index=False))
    summary.to_csv(OUT / "summary.csv", index=False)
    # one workbook: summary, in-sample steps (s1..s10), scoreboards, then long series
    rank = lambda f: (0 if "summary" in f else 1 if os.path.basename(f).startswith("s") and "scoreboard" not in f
                      else 2 if "scoreboard" in f or "release" in f else 3, f)
    files = sorted(glob.glob(str(OUT / "*.csv")), key=rank)
    with pd.ExcelWriter(OUT / "all_results.xlsx") as xw:
        for f in files:
            sheet = (os.path.basename(f)[:-4].replace("forecasts_", "fc_")
                     .replace("cumulative_loss_", "cumloss_").replace("scoreboard_", "score_"))[:31]
            pd.read_csv(f).to_excel(xw, sheet_name=sheet, index=False)
    print(f"\nWrote {OUT / 'all_results.xlsx'} ({len(files)} tabs) and figures to {cfg.FIG_DIR}")


def step12_report_tables():
    step(12, "FORMATTED REPORT TABLES AND FIGURES")
    report_tables.build(OUT)


# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-share", type=float, default=cfg.EVAL_SHARE)
    ap.add_argument("--window", type=int, default=cfg.ROLL_WINDOW)
    ap.add_argument("--quick", action="store_true", help="rolling, h = 1, skip step 10")
    ap.add_argument("--out", default=None,
                    help="output folder for this run (default: outputs/, or outputs/quick/ with --quick)")
    args = ap.parse_args()
    out = Path(args.out) if args.out else (cfg.OUTPUT_DIR / "quick" if args.quick else cfg.OUTPUT_DIR)
    if not out.is_absolute():
        out = cfg.ROOT / out
    set_output_dir(out)
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Writing all outputs for this run to: {OUT}")
    for old in glob.glob(str(OUT / "*.csv")):        # clears only THIS run's folder (not sub-folders)
        os.remove(old)
    t_start = time.time()

    df, est, R = step1_data(args.eval_share, args.window)
    step2_descriptives(df, est, R)
    step3_stationarity(est)
    step4_collinearity(est)
    step5_ols(est)
    order = step6_arima(est)
    g_spec = step7_volatility(est)

    schemes = ("rolling",) if args.quick else cfg.SCHEMES
    horizons = (1,) if args.quick else cfg.HORIZONS
    runs, summary = step8_out_of_sample(df, R, args.window, order, g_spec, schemes, horizons)
    step9_figures(runs)
    if not args.quick:
        step10_window_sensitivity(df, R, g_spec, order)
    step11_summary(summary)
    step12_report_tables()
    print(f"\nTotal run time: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
