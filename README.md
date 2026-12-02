# Forecasting Horserace: German 10y Bund yield

FIN41660 Financial Econometrics group project (UCD Smurfit). Models compete to forecast the
daily change in the 10-year Bund yield (mean race) and its variance (volatility race).

Tested with Python 3.14 on macOS.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

- App: `streamlit run app.py`
- Reproduce all numbers: `python reproduce.py`
- Descriptive statistics, stationarity and collinearity tables: `python descriptives.py`
- Tests: `python -m pytest -q`

## Data

`data/bund_dataset.csv`: one row per Bund (TARGET) trading day, 2 Jan 2012 to 25 Nov 2026.
Row t holds only information known at 07:00 Dublin time on day t (regressors are already lagged).
See `contract.py` for the timing convention shared by all models.
