# CLAUDE.md – briefing for AI assistants on the Bund Forecasting Horserace

You are helping a small group of MSc students (UCD, FIN41660 Financial Econometrics) with their group
project. Read this whole file before doing anything. Ask the user if something here conflicts with
their request.

## 1. The project in five lines
- **Task (from the brief):** build an interactive Python app (game or dashboard) plus a standalone
  `reproduce.py` that compares OLS, ARIMA and GARCH forecasts out of sample against naive benchmarks,
  with a report (≤ 20 pages), a video (≤ 10 min) and contribution and AI-use statements.
  **Deadline: Friday 18 December 2026, 23:30** (ZIP on Brightspace; video to Brightspace and Google Drive).
- **Series:** daily change in the German 10-year Bund yield, `dy_bp` (basis points), 2 Jan 2012 – 25 Nov 2026, 3,780 days.
- **Mean race:** random walk (forecast 0) vs OLS, OLS with own lag, ARIMA (BIC order), ARMA(1,1), ARIMA-GARCH.
- **Volatility race:** constant variance vs GARCH (BIC spec) and EWMA (λ = 0.94). GARCH-X (ECB dummy in the variance) is an appendix extension only (`VAR_EXTENSIONS` in config).
- **Design:** 75/25 split (945 forecast origins from 9 Mar 2023); rolling 1,890-day (0.5T) and recursive windows; h = 1 and h = 5.

## 2. Rules you must never break
1. **Timing.** Row t is the forecast origin at 07:00 Dublin time on day t. Every `x*` column in row t is
   already known then; `dy_bp[t]` happens later that day. Regress `dy_bp[t]` on `x[t]` from the **same row**.
   **Never shift or lag the X columns again.** Never use same-day US moves (that would be look-ahead).
2. **No look-ahead in model choice.** Specifications (ARIMA order, GARCH variant, regressor set) are chosen on
   the estimation window only (rows `< R`) and frozen before forecasting. Never tune on the evaluation window.
3. **h = 5 direct OLS:** training pairs `(Y5_s, x_s)` only for `s <= t - 5` (the `s_end = t - h + 1` line).
4. **One source of truth.** The app and `reproduce.py` must import the same modules, so the numbers match by
   construction. No model or evaluation code inside notebooks or the app.
5. **Settings live in `config.py` only.** Do not hard-code columns, windows or model lists elsewhere.
6. **Never edit `outputs/` by hand**; change code and rerun `reproduce.py` (it clears old CSVs).
7. **Evaluation code is hand-written** (`evaluation.py`, numpy/scipy only); the brief requires the group to
   write or demonstrably understand the losses and the DM test. Do not swap in a library DM test.
8. Keep `requirements.txt` pinned; add any new package with its exact version.
9. **Stay with the course methods for headline results** (Lectures 1-12): DM against N(0,1) with Newey-West LRV, bandwidth h-1;
   constant-variance and EWMA benchmarks; rolling window 0.5T-0.75T. Methods beyond the slides (HLN, GARCH-X) are robustness
   checks or appendix extensions; the Pesaran-Timmermann test is the brief's optional direction test. Say "OLS with own lag",
   not "ARX" (the internal code name `ols_arx` is fine).

## 3. Code map (all in the project root)
| File | Role |
|---|---|
| `config.py` | All settings, column names, model lists (`MEAN_MODELS`, `VAR_MODELS`, pairs) |
| `data_io.py` | `load_data` (validates, adds `dy_lag1`), `split_point`, `h_step_target`, `check_timing` |
| `diagnostics.py` | Estimation-window analysis: descriptives, ADF/KPSS, VIF, `fit_ols` (HAC), `select_arima` (BIC), `fit_arima`, `arch_lm`, `select_garch` (BIC) |
| `garchx.py` | Own GARCH(1,1)-t-X likelihood (`fit`, `standard_errors`, `forecast_variance`, `insample_table` with LR test) |
| `forecasting.py` | `mean_forecasts` and `variance_forecasts`: the rolling/recursive out-of-sample loops |
| `evaluation.py` | SE/AE/QLIKE, `long_run_variance`, `diebold_mariano` (HAC + HLN), `clark_west`, `mincer_zarnowitz`, `pesaran_timmermann`, scoreboards, release-day breakdown, cumulative losses |
| `figures.py` | All figures (matplotlib OO API, 300 dpi) to `outputs/figures/` |
| `report_tables.py` | Step 12: 13 formatted tables + appendix A1-A2 (GARCH-X) to `results_book.xlsx` and `report_tables.docx` (+ figures) |
| `reproduce.py` | Steps 1–12 in report order; `--quick` (rolling, h = 1), `--eval-share`, `--window` |
| `app.py` | Streamlit app: Trading Day (game), Research Desk (evaluation window/horizon/split controls), Data Room; reads outputs/, calls `evaluation.py` |
| `game.py` / `ui.py` | Game logic (regimes, scoring, race standings, demo days, skill test) / presentation only (CSS, race track, cards) |
| `tests/` | `python -m pytest -q`: timing/alignment checks, game logic, app reproduces reproduce.py |
| `data/` | `bund_dataset.csv` (input), `SOURCES.md`, `cleaning_log.txt` |

Run: `python reproduce.py` (~4 min) or, in Spyder, `%cd` to the folder then `%run reproduce.py`.
Each run writes only to its own folder: full run → `outputs/`, `--quick` → `outputs/quick/`, `--out <folder>` for anything else.
App precompute: `--eval-share 0.20/0.25/0.30 --out outputs/eval20|25|30` (each run re-selects models on its own estimation window).
Every run writes `run_info.json` (dates, sizes); report-table notes read it, so nothing date-specific is hard-coded.
Environment: conda env `bund`, Python 3.13, `pip install -r requirements.txt`.

## 4. Data columns
`y10` level (%), `dy_bp` target; `x1_d_ust10` overnight US 10y change (bp); `x2_d_bund2y` yesterday's Bund 2y change;
`x3_d_spread` change in euro all-issuers minus AAA 10y spread; `x4_d_vix` VIX change; `x5_dln_brent` Brent log return (%);
`x6_ecb_meeting` scheduled ECB decision day (raw); **`x6_ecb_dayafter` = the dummy the models use** (1 on the Bund day after a decision,
because Bundesbank prices are fixed around noon and the ECB announces at 13:45/14:15 CET); `dy_lag1`. Both derived columns are created in `load_data`.
`dy_bp` is a **noon-to-noon** change, not close-to-close.

## 5. Current results (master run v3.3; reproduce these before changing anything)
- OLS x1 coefficient 0.4479 (z ≈ 23), in-sample R² 0.248; the day-after-ECB dummy has no mean effect (−0.06 bp, p 0.93).
  BIC picks ARMA(0,0); GARCH(1,1)-t chosen. GARCH-X with the day-after dummy: δ = 2.89 (p 0.019), LR = 6.00, p = 0.014.
- Theil U (rolling 1,890, h = 1): OLS 0.8465, OLS with own lag 0.8409, ARIMA 1.0002, ARMA(1,1) 1.0003, ARIMA-GARCH 1.0001.
  OLS vs RW: DM p ≈ 4e-12, Clark–West p ≈ 5e-30; hit rate ≈ 70%. Own lag vs OLS: not significant.
- h = 5: OLS U 0.978 (rolling), DM p = 0.024.
- Volatility (rolling, h = 1): GARCH QLIKE diff −0.168 (DM p 0.002); EWMA −0.158 (p 0.011); GARCH vs EWMA not significant (p 0.33).
  **GARCH-X: significant in-sample but no better out of sample** (vs GARCH DM +1.81, p 0.07, i.e. slightly worse) → stays in the appendix.
- Day after ECB decisions (30 days in evaluation): OLS has **no** edge over the RW (RMSE 4.94 vs 4.86) because ECB news is not
  predictable from overnight US moves; on all other days OLS 4.07 vs 4.84.
- Cross-platform: ARMA(1,1) and GARCH-X can differ in the 4th decimal (numerical optimisation); everything else is exact.

## 6. Status and next tasks
Done: data, all models, diagnostics, out-of-sample loops, evaluation, GARCH-X, robustness, figures, formatted tables.
Next:
1. **Streamlit app, "Follow the Sun" game**: the Play tab shows history to the origin plus the 07:00 overnight dashboard;
   the player calls tomorrow's change (bp) and a volatility regime (low/med/high); reveal the outcome vs OLS/ARIMA/GARCH/RW;
   a scoreboard after 20 rounds and a mini DM "was it skill?". The **Analyst tab** must let the user change the evaluation
   window and horizon and see results update (required). Use `st.cache_data`; import the existing modules; validate inputs so
   the app never crashes (e.g. window longer than the sample). An optional leaderboard can live in SQLite/CSV.
2. Open decisions: main mean model (OLS vs OLS with own lag); whether to keep the ECB dummy in the OLS mean equation (no effect there).
   Bundesbank timing is settled: reference prices are fixed around noon (Bundesbank statistics page).
3. Report (use `outputs/report_tables.docx`), video, contribution statement, AI-use statement. GitHub repo recommended.

## 7. How to work with this group
- Be direct, concise and scannable; give a bottom-line first. They work hands-on in Spyder (Mac and Windows) and
  some members use Jupyter: give exact commands and say where to type them (Terminal / Anaconda Prompt vs Spyder console).
- In Spyder, `%pip` is blocked: install with `import sys; !"{sys.executable}" -m pip install <pkg>`. Restart the kernel after code edits.
- When changing code: keep the module structure, update `config.py` / `README.md` / `requirements.txt` if needed, and
  rerun `reproduce.py --quick` to confirm the reference numbers above still hold.
- Explain the econometrics behind any change (it must be defensible in the report and the video).
- **AI-use statement:** the brief requires documenting AI use (tools, 3–6 prompts, at least one wrong AI output and the fix).
  When you get something wrong or it does not fit the data, say so clearly so the user can log it.
- The students remain responsible for every number and claim; do not invent results. Run the code instead.
