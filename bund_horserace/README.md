# Bund Forecasting Horserace (FIN41660)

Forecasting the daily change in the German 10-year Bund yield with OLS, ARIMA and GARCH,
evaluated out of sample against naive benchmarks.

## Install and run

```bash
conda create -n bund python=3.13 -y && conda activate bund      # or: python -m venv .venv
pip install -r requirements.txt
python reproduce.py --quick      # rolling window, h = 1, no robustness step (~1 min)
python reproduce.py              # everything (~5 min)
```

In Spyder: set the interpreter to the `bund` environment, then `%cd` to this folder and `%run reproduce.py`.
Options: `--eval-share 0.3` (evaluation window share), `--window 1000` (rolling window length).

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
| 10 | Robustness: rolling window length 750 / 1250 / 1750 | `s10_*`, figure 14 |
| 11 | Summary and Excel workbook | `summary.csv`, `all_results.xlsx` |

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
| `figures.py` | All figures (PNG, `outputs/figures/`). |
| `reproduce.py` | Runs steps 1-11 and prints every number used in the app and report. |

## Entrants

| Mean race | Volatility race |
|---|---|
| Random walk (benchmark, forecast = 0) | Constant window variance (benchmark) |
| OLS: x1-x6 | 20-day rolling variance |
| OLS + own lag (dy_{t-1}) | GARCH: specification chosen by BIC |
| ARIMA: order chosen by BIC | GARCH-X: GARCH(1,1)-t + ECB dummy in the variance |
| ARMA(1,1): sensitivity | |
| ARIMA-GARCH: AR mean with GARCH errors | |

## Design decisions

* **Timing.** Row *t* is the forecast origin at 07:00 Dublin on Bund day *t*. `dy_bp[t]` is the change from the
  close of *t-1* to *t*; every `x*` in row *t* is known at 07:00 on day *t*. The model regresses `dy_t` on `x_t`
  from the same row - the regressors are already lagged and must not be shifted again.
* **No look-ahead.** Specifications are chosen on the estimation window only. For h = 5 (direct OLS), only pairs whose
  5-day target is fully observed before the origin are used.
* **Re-estimation.** OLS daily; ARIMA every 5 origins; GARCH and GARCH-X every 20 origins, with the filter updated daily
  at fixed parameters (allowed by the brief: "re-estimate, or at least update").
* **Tests.** DM for every model vs benchmark and for head-to-head pairs; Clark-West because OLS and ARIMA nest the random
  walk, which makes DM conservative. Mincer-Zarnowitz and Pesaran-Timmermann are skipped (NaN) for near-constant forecasts.
* **ARIMA-GARCH.** `arch` supports AR but not MA mean terms, so an ARMA(p,q) order maps to AR(p) with GARCH errors.

## Data

See `data/SOURCES.md` and `data/cleaning_log.txt`.
