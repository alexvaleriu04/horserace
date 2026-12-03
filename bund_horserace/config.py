"""Project-wide settings. Change values here, never inside the other modules.

Timing convention (set by data.py, verified in data_io.check_timing()):
    Row t holds the forecast origin at 07:00 Dublin time on Bund trading day t.
    - dy_bp[t]  = y10[t] - y10[t-1]          (target, basis points)
    - x*_[t]    = information known at 07:00 on day t
                  (US/oil/VIX moves up to the previous US close, Bund 2y and
                  euro spread moves up to the previous European close,
                  ECB meeting dummy for day t - known in advance)
    So y_t is regressed on x_t from the SAME row. Do not lag the regressors again.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "bund_dataset.csv"
OUTPUT_DIR = ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"

# ------------------------------------------------------------------ variables
LEVEL = "y10"                     # 10y Bund yield, % p.a.
TARGET = "dy_bp"                  # daily change, bp
LAG = "dy_lag1"                   # yesterday's change (created in data_io.load_data)
ECB = "x6_ecb_meeting"            # scheduled ECB decision day dummy
X_COLS = [
    "x1_d_ust10",                 # US 10y change, bp
    "x2_d_bund2y",                # Bund 2y change, bp
    "x3_d_spread",                # euro all-issuers minus AAA 10y spread change, bp
    "x4_d_vix",                   # VIX change, index points
    "x5_dln_brent",               # Brent log return, %
    ECB,                          # 1 on scheduled ECB decision days
]
X_COLS_ARX = X_COLS + [LAG]       # OLS variant with the own lag

# ------------------------------------------------------------------ design
EVAL_SHARE = 0.25                 # last 25% of rows = evaluation window
ROLL_WINDOW = 1250                # rolling window length (~5 trading years), fixed a priori
HORIZONS = (1, 5)
SCHEMES = ("rolling", "recursive")
WINDOW_SENSITIVITY = (750, 1250, 1750)   # robustness only - never used to choose the window

# ------------------------------------------------------------------ models
ARIMA_MAX_P = 2
ARIMA_MAX_Q = 2
ARIMA_SENSITIVITY_ORDER = (1, 0, 1)      # reported alongside the BIC choice
ARIMA_REFIT_EVERY = 5             # re-estimate every k origins, re-filter daily
GARCH_REFIT_EVERY = 20            # same idea for GARCH and GARCH-X
EGARCH_SIMS = 1000                # simulation draws for EGARCH h > 1 forecasts
HAC_LAGS_INSAMPLE = 5             # Newey-West lags for in-sample OLS inference
SEED = 41660

# ------------------------------------------------------------------ entrants
MEAN_MODELS = ("ols", "ols_arx", "arima", "arma11", "arima_garch")
MEAN_PAIRS = (("ols", "arima"), ("ols_arx", "ols"))      # head-to-head DM tests
VAR_MODELS = ("garch", "garch_x", "roll20")
VAR_PAIRS = (("garch_x", "garch"),)
