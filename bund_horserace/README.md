# Bund Forecasting Horserace (FIN41660)

Forecasting the daily change in the German 10-year Bund yield with OLS, ARIMA and GARCH,
evaluated out of sample against naive benchmarks.

## Install and run

```bash
conda create -n bund python=3.13 -y && conda activate bund      # or: python -m venv .venv
pip install -r requirements.txt
python reproduce.py --quick      # rolling window, h = 1, no robustness step (~1 min)
python reproduce.py              # everything (~4 min)
```

In Spyder: set the interpreter to the `bund` environment, then `%cd` to this folder and `%run reproduce.py`.
Options: `--eval-share 0.3` (evaluation window share), `--window 1000` (rolling window length),
`--out outputs/eval30` (output folder for this run). A run only clears and writes its own folder: the full run writes to
`outputs/`, `--quick` writes to `outputs/quick/`. For the app, precompute one folder per evaluation window:

```bash
python reproduce.py --eval-share 0.20 --out outputs/eval20
python reproduce.py --eval-share 0.25 --out outputs/eval25
python reproduce.py --eval-share 0.30 --out outputs/eval30
```
Each run re-selects ARIMA/GARCH on its own estimation window, so every option stays a genuine out-of-sample exercise.
(The eval25 run duplicates the main run in `outputs/`, so it is optional.)

Python 3.13 or 3.14. Python 3.15 is not supported by the pinned pandas 3.0.5 (no ready-made package).

## The app

```bash
streamlit run app.py             # needs the main run in outputs/; extra splits are picked up automatically
python -m pytest -q              # tests: game logic, and the app reproduces reproduce.py's scoreboards
```

| Tab | What it does |
|---|---|
| Trading Day (game) | "Follow the Sun": at 07:00 on a real evaluation-window day the player sees the yield up to yesterday and the overnight dashboard (US 10y, VIX, Brent, Bund 2y, spread, ECB decision), calls today's change in bp and a volatility regime (Calm / Normal / Stormy = terciles of \|Δy\| on the estimation window), and is scored against OLS, ARIMA, GARCH and the random walk. 5, 10 or 20 rounds; Hard mode hides the dashboard. An animated race track with a standings overlay shows the running score after every round: each horse's lead over the random walk is its cumulative squared-error gain, the game version of the cumulative loss differential. Demo mode replays 5 fixed, rule-chosen days (for presentations). End screen: RMSE vs the random walk, a Diebold-Mariano "was it skill?" test with the chance that even OLS would pass in so few rounds, and a leaderboard (`app_data/leaderboard.csv`). |
| Research Desk | Headline cards for the winner of each race, then evaluation split (20/25/30%, one reproduce.py run each), window scheme, horizon, and the number of most recent forecasts evaluated (250 up to the full window). Scoreboards, DM and Clark-West tests, forecast and cumulative-loss plots and the day-after-ECB breakdown are recomputed with `evaluation.py`; at the full window the app confirms they are identical to `reproduce.py`'s CSVs. |
| Data Room | The series with the evaluation window, descriptive statistics, ADF/KPSS, correlations, VIF and the timing check. |

`app.py` reads reproduce.py's output folders and calls `evaluation.py`; it contains no model code. Game logic (regimes,
scoring, the race standings, demo days, the skill test) is in `game.py`; the look (CSS theme, title screen, race
track, cards) is in `ui.py` and `.streamlit/config.toml`; app settings are in the app section of `config.py`. The pixel fonts
(Press Start 2P, VT323, Share Tech Mono) are bundled in `static/fonts/` under the SIL Open Font Licence, so the app looks the
same offline. A shorter evaluation window
is the most recent part of the same real-time forecasts, so it is still genuinely out of sample.

## What reproduce.py does, in order

| Step | Content | Outputs |
|---|---|---|
| 1 | Data, sample split, timing (look-ahead) check | `s1_*` |
| 2 | Descriptive statistics, stylised facts | `s2_*`, figures 1-4 |
| 3 | ADF and KPSS | `s3_*` |
| 4 | Correlations, VIF, condition number | `s4_*` |
| 5 | OLS in-sample (main + own-lag variant), HAC errors, diagnostics | `s5_*` |
| 6 | ARIMA order by BIC, ARMA(1,1) sensitivity, Ljung-Box | `s6_*` |
| 7 | ARCH-LM, GARCH selection by BIC, GARCH-X with ECB dummy (LR test) | `s7_*` |
| 8 | Out-of-sample forecasts and evaluation, rolling + recursive, h = 1 and 5 | `forecasts_*`, `scoreboard_*`, `cumulative_loss_*`, `ols_betas_*`, `release_days_*` |
| 9 | Forecast figures | figures 10-13 |
| 10 | Robustness: rolling window 1,250 / 1,890 / 2,500; DM with vs without HLN | `s10_*`, figure 14 |
| 11 | Summary and raw Excel workbook (every table, unformatted) | `summary.csv`, `all_results.xlsx` |
| 12 | Formatted report tables (13 + appendix A1-A2) and all figures with captions | `results_book.xlsx`, `report_tables.docx` |

Steps 2-7 use the estimation window only; every specification is frozen before step 8.

## Files

| File | Purpose |
|---|---|
| `config.py` | All settings: columns, split, windows, refit frequency, list of entrants. Timing convention documented here. |
| `data_io.py` | Loads and validates `data/bund_dataset.csv` (built by `data.py`), adds the own lag, builds h-step targets, timing check. |
| `diagnostics.py` | Estimation-window analysis (steps 2-7). |
| `garchx.py` | Hand-written GARCH(1,1)-t-X likelihood (ECB dummy in the variance), standard errors, LR test, forecasts. |
| `forecasting.py` | Rolling / recursive out-of-sample loops for both races. |
| `evaluation.py` | Hand-written losses (SE, AE, QLIKE), Theil's U, Diebold-Mariano (HAC + HLN), Clark-West, Mincer-Zarnowitz, hit rate, Pesaran-Timmermann, release-day breakdown, cumulative loss differentials. |
| `figures.py` | All figures (PNG at 300 dpi, `outputs/figures/`). |
| `report_tables.py` | Step 12: formats saved results into numbered report tables (Excel + Word) and assembles figures with captions. Can be rerun alone: `python report_tables.py`. |
| `reproduce.py` | Runs steps 1-12 and prints every number used in the app and report. |
| `CLAUDE.md` | Briefing file for AI assistants (project context, rules, status). Read automatically by Claude Code. |

## Entrants

| Mean race | Volatility race |
|---|---|
| Random walk (benchmark, forecast = 0) | Constant window variance (benchmark) |
| OLS: x1-x6 | GARCH: specification chosen by BIC |
| OLS with own lag (dy_{t-1}) | EWMA, λ = 0.94 (RiskMetrics) |
| ARIMA: order chosen by BIC | *Appendix only:* GARCH-X, GARCH(1,1)-t + ECB dummy in the variance |
| ARMA(1,1): sensitivity | |
| ARIMA-GARCH: AR mean with GARCH errors | |

## Design decisions

* **Timing.** Row *t* is the forecast origin at 07:00 Dublin on Bund day *t*. `dy_bp[t]` is the noon-to-noon change from
  *t-1* to *t* (Bundesbank reference prices are fixed around noon); every `x*` in row *t* is known at 07:00 on day *t*. The model regresses `dy_t` on `x_t`
  from the same row - the regressors are already lagged and must not be shifted again.
* **No look-ahead.** Specifications are chosen on the estimation window only. For h = 5 (direct OLS), only pairs whose
  5-day target is fully observed before the origin are used.
* **ECB dummy.** `x6_ecb_dayafter` = 1 on the Bund day *after* a scheduled ECB decision (built in `data_io.load_data`
  from `x6_ecb_meeting`). The ECB announces at 13:45/14:15 CET, after the Bundesbank's noon fixing, so the news enters
  the next day's yield change. Known in advance from the published calendar.
* **Window.** Rolling window of 1,890 days = 0.5T (course rule of thumb 0.5T-0.75T); 1,250 and 2,500 reported as robustness.
* **Benchmarks.** Mean: random walk (forecast change = 0). Variance: constant window variance; EWMA (λ = 0.94) also competes.
* **Re-estimation.** OLS daily; ARIMA every 5 origins; GARCH and GARCH-X every 20 origins, with the filter updated daily
  at fixed parameters (allowed by the brief: "re-estimate, or at least update").
* **Tests.** DM as in the course (Lecture 12): N(0,1) critical values, Newey-West long-run variance with bandwidth h-1, for
  every model vs benchmark and head-to-head pairs (`DM_HLN = True` in `config.py` adds the Harvey-Leybourne-Newbold
  correction; Step 10 shows it changes nothing). Clark-West because OLS and ARIMA nest the random walk, which makes DM conservative. Mincer-Zarnowitz and Pesaran-Timmermann are skipped (NaN) for near-constant forecasts.
* **ARIMA-GARCH.** `arch` supports AR but not MA mean terms, so an ARMA(p,q) order maps to AR(p) with GARCH errors.

## Data

See `data/SOURCES.md` and `data/cleaning_log.txt`.
