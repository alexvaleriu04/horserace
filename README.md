# Forecasting Horserace: German 10-year Bund yield

FIN41660 Financial Econometrics group project.

Everything is in the `bund_horserace/` folder. Start with `bund_horserace/README.md`
for installation, `reproduce.py` and the app.

## Quick start

**Option A – no installation:** open the hosted app at https://bund-horserace.streamlit.app

**Option B – run locally** (about 6 minutes; Python 3.13):

```bash
cd bund_horserace
conda create -n bund python=3.13 -y
conda activate bund
pip install -r requirements.txt
python reproduce.py          # ~4 min: all numbers in the report; needed before the app
streamlit run app.py         # opens the app at http://localhost:8501
```

Windows: run the commands in the Anaconda Prompt (Start menu). Without conda, use
`py -3.13 -m venv .venv` and `.venv\Scripts\activate` (macOS: `python3.13 -m venv .venv`
and `source .venv/bin/activate`), then continue from `pip install`.

Optional, for the 20% and 30% evaluation splits in the app: `python reproduce.py --eval-share 0.20 --out outputs/eval20` and `python reproduce.py --eval-share 0.30 --out outputs/eval30`.
