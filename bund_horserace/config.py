"""Project-wide settings. Change values here, never inside the other modules.

Timing convention (set by data.py, verified in data_io.check_timing()):
    Row t holds the forecast origin at 07:00 Dublin time on Bund trading day t.
    - dy_bp[t]  = y10[t] - y10[t-1]  (target, bp). Bundesbank yields come from reference prices fixed
                  around NOON, so dy is a noon-to-noon change.
    - x*_[t]    = information known at 07:00 on day t
                  (US/oil/VIX moves up to the previous US close, Bund 2y and spread moves up to the
                  previous day, and the day-after-ECB-decision dummy, known from the published calendar)
    So y_t is regressed on x_t from the SAME row. Do not lag the regressors again.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "bund_dataset.csv"
OUTPUT_DIR = ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"     # both are re-pointed by reproduce.py --out (one folder per run)

# ------------------------------------------------------------------ variables
LEVEL = "y10"                     # 10y Bund yield, % p.a.
TARGET = "dy_bp"                  # daily change, bp
LAG = "dy_lag1"                   # yesterday's change (created in data_io.load_data)
ECB_MEETING = "x6_ecb_meeting"    # raw column: 1 on scheduled ECB decision days (from data.py)
ECB = "x6_ecb_dayafter"           # dummy USED in the models: 1 on the Bund day AFTER a scheduled decision.
                                  # Bundesbank reference prices are fixed around noon; the ECB announces at
                                  # 13:45/14:15 CET, so a decision on day t enters dy on the next Bund day.
                                  # Built in data_io.load_data; known in advance from the published calendar.
X_COLS = [
    "x1_d_ust10",                 # US 10y change, bp
    "x2_d_bund2y",                # Bund 2y change, bp
    "x3_d_spread",                # euro all-issuers minus AAA 10y spread change, bp
    "x4_d_vix",                   # VIX change, index points
    "x5_dln_brent",               # Brent log return, %
    ECB,                          # 1 on the Bund day after a scheduled ECB decision
]
X_COLS_ARX = X_COLS + [LAG]       # OLS variant with the own lag

# ------------------------------------------------------------------ design
EVAL_SHARE = 0.25                 # last 25% of rows = evaluation window
ROLL_WINDOW = 1890                # rolling window = 0.5T (course rule of thumb 0.5T-0.75T, Lecture 12 slide 47)
HORIZONS = (1, 5)
SCHEMES = ("rolling", "recursive")
WINDOW_SENSITIVITY = (1250, 1890, 2500)  # robustness only - never used to choose the window

# ------------------------------------------------------------------ models
ARIMA_MAX_P = 2
ARIMA_MAX_Q = 2
ARIMA_SENSITIVITY_ORDER = (1, 0, 1)      # reported alongside the BIC choice
ARIMA_REFIT_EVERY = 5             # re-estimate every k origins, re-filter daily
GARCH_REFIT_EVERY = 20            # same idea for GARCH and GARCH-X
EGARCH_SIMS = 1000                # simulation draws for EGARCH h > 1 forecasts
HAC_LAGS_INSAMPLE = 5             # Newey-West lags for in-sample OLS inference
EWMA_LAMBDA = 0.94                # RiskMetrics EWMA volatility benchmark (Lecture 11 slide 38)
DM_HLN = False                    # False = course DM test: N(0,1), Newey-West LRV with bandwidth h-1 (Lecture 12)
                                  # True  = add the Harvey-Leybourne-Newbold small-sample correction, t(P-1)
SEED = 41660

# ------------------------------------------------------------------ entrants
MEAN_MODELS = ("ols", "ols_arx", "arima", "arma11", "arima_garch")
MEAN_PAIRS = (("ols", "arima"), ("ols_arx", "ols"))      # head-to-head DM tests
VAR_MODELS = ("garch", "ewma")                           # main volatility race (benchmark: const_var)
VAR_EXTENSIONS = ("garch_x",)                            # appendix only; set to () to drop GARCH-X entirely
VAR_PAIRS = (("garch", "ewma"), ("garch_x", "garch"))

# ------------------------------------------------------------------ app (app.py, game.py)
APP_DATA_DIR = ROOT / "app_data"                 # NOT in outputs/: reproduce.py clears its output folder
LEADERBOARD_PATH = APP_DATA_DIR / "leaderboard.csv"
APP_MIN_EVAL_ORIGINS = 250        # brief: at least 250 daily out-of-sample forecasts
GAME_ROUNDS = (5, 10, 20)         # rounds per game the player can choose
GAME_DEFAULT_ROUNDS = 10
GAME_SCHEME, GAME_H = "rolling", 1                # the game replays the main run's one-day forecasts
GAME_HISTORY_DAYS = 60            # days of history shown before each forecast origin
GAME_CALL_RANGE = (-100, 100)     # allowed player call in bp, whole bp (largest daily move in the sample: 30 bp)
REGIMES = ("Calm", "Normal", "Stormy")            # terciles of |dy| on the estimation window
GAME_DEMO_ROUNDS = 5              # demo mode: fixed, rule-based days (game.demo_origins), same every take
APP_COLORS = {"You": "#FF5C8A", "OLS": "#5CE1E6", "ARIMA": "#FFC857", "Random walk": "#9AA6B2",
              "GARCH": "#5CE1E6", "EWMA": "#FFC857", "Constant variance": "#9AA6B2"}
