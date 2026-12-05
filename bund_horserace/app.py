"""Follow the Sun: the Bund forecasting horserace as a Streamlit app.

    python reproduce.py                                   # main run -> outputs/
    python reproduce.py --eval-share 0.2 --out outputs/eval20   # optional extra runs (other splits)
    python reproduce.py --eval-share 0.3 --out outputs/eval30
    streamlit run app.py

Tabs
    Play     The game. At 07:00 Dublin time the overnight news from New York is in; call today's
             Bund move and volatility regime, then see how OLS, ARIMA, GARCH and the random walk did.
    Analyst  The forecasting comparison. Choose the run (20/25/30% evaluation split, each with models
             re-selected on its own estimation window), the window scheme, the horizon and how many of
             the most recent forecasts to evaluate; scoreboards, tests and plots update.
    Data     The dataset, descriptive statistics, stationarity, collinearity and the timing check.

Every number comes from reproduce.py's CSVs and from the project's own evaluation.py, so the app and
reproduce.py agree by construction. No model or evaluation code lives here (CLAUDE.md rule 4).
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import config as cfg
import data_io
import evaluation as ev
import game
from figures import COLORS, LABELS

OUT = cfg.OUTPUT_DIR
VAR_ALL = tuple(cfg.VAR_MODELS) + tuple(cfg.VAR_EXTENSIONS)
LABELS = {**LABELS, "actual": "Actual"}
st.set_page_config(page_title="Follow the Sun: Bund horserace", page_icon="☀️", layout="wide")


# =============================================================================== data access
def find_runs() -> dict[str, str]:
    """Output folders written by reproduce.py: outputs/ (main run) plus any sub-folder made with --out."""
    if not OUT.exists():
        return {}
    folders = [OUT] + sorted(p for p in OUT.iterdir() if p.is_dir() and p.name != "figures")
    runs = []
    for d in folders:
        if not (d / "forecasts_mean_rolling_h1.csv").exists():
            continue
        info = read_info(str(d))
        share = info.get("eval_share", cfg.EVAL_SHARE)
        text = (f"{share:.0%} evaluation split · {info.get('n_eval', '?')} forecasts from "
                f"{info.get('eval_start', '?')} · rolling window {info.get('roll_window', '?')}")
        if d == OUT:
            text += " (main run)"
        if d.name == "quick":
            text += " (quick run: rolling, h = 1 only)"
        runs.append((share, d != OUT, text, str(d)))
    return {text: path for _, _, text, path in sorted(runs)}


@st.cache_data
def read_info(run: str) -> dict:
    path = Path(run) / "run_info.json"
    try:
        return json.loads(path.read_text()) if path.exists() else {}
    except (OSError, json.JSONDecodeError):
        return {}


def run_combos(run: str) -> list[tuple[str, int]]:
    """(scheme, h) combinations whose forecast files exist in this run."""
    d = Path(run)
    return [(s, h) for s in cfg.SCHEMES for h in cfg.HORIZONS
            if (d / f"forecasts_mean_{s}_h{h}.csv").exists() and (d / f"forecasts_var_{s}_h{h}.csv").exists()]


@st.cache_data
def load_run(run: str, scheme: str, h: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    d, tag = Path(run), f"{scheme}_h{h}"
    fc = pd.read_csv(d / f"forecasts_mean_{tag}.csv", index_col="date", parse_dates=True)
    vf = pd.read_csv(d / f"forecasts_var_{tag}.csv", index_col="date", parse_dates=True)
    return fc, vf


@st.cache_data
def load_table(run: str, name: str) -> pd.DataFrame | None:
    path = Path(run) / f"{name}.csv"
    return pd.read_csv(path, index_col=0) if path.exists() else None


@st.cache_data
def load_dataset() -> pd.DataFrame:
    return data_io.load_data()


def split_of(run: str, n: int) -> int:
    """Row position of the first forecast origin of a run (= size of its estimation window)."""
    return int(read_info(run).get("n_est", data_io.split_point(n, cfg.EVAL_SHARE)))


@st.cache_data
def scoreboards(run: str, scheme: str, h: int, n_eval: int):
    """Scoreboards on the most recent n_eval forecast origins of one run, computed by evaluation.py.

    The run's specifications were chosen on its estimation window, which lies entirely before every
    origin, so a shorter evaluation window is still a genuine out-of-sample comparison: it is the
    tail of the same real-time forecasts."""
    fc, vf = load_run(run, scheme, h)
    fc, vf = fc.iloc[-n_eval:], vf.iloc[-n_eval:]
    mb = ev.mean_scoreboard(fc, h, cfg.MEAN_MODELS, cfg.MEAN_PAIRS)
    vb = ev.variance_scoreboard(vf, h, VAR_ALL, cfg.VAR_PAIRS)
    cum = ev.cumulative_loss_table(fc, vf, cfg.MEAN_MODELS, VAR_ALL)
    rd = (ev.release_day_breakdown(fc, vf, load_dataset()[cfg.ECB], cfg.MEAN_MODELS, VAR_ALL)
          if h == 1 else None)
    return mb, vb, cum, rd


def matches_reproduce(computed: pd.DataFrame, run: str, name: str) -> bool | None:
    """True if a scoreboard computed here equals the one reproduce.py saved (full window only)."""
    saved = load_table(run, name)
    if saved is None:
        return None
    try:
        saved = saved.reindex(index=computed.index, columns=computed.columns).astype(float)
        return bool(np.allclose(computed.astype(float).values, saved.values, rtol=1e-9, atol=1e-12,
                                equal_nan=True))
    except (ValueError, TypeError):
        return False


# =============================================================================== formatting
def label(m: str) -> str:
    if " vs " in m:
        a, b = m.split(" vs ")
        return f"{LABELS.get(a, a)} vs {LABELS.get(b, b)}"
    return LABELS.get(m, m)


def bp(x: float) -> str:
    """Signed basis points; no '+' on a zero move."""
    return "0 bp" if round(x) == 0 else f"{x:+.0f} bp"


def pval(p) -> str:
    if p is None or pd.isna(p):
        return "–"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def num(x, d=2) -> str:
    return "–" if pd.isna(x) else f"{x:.{d}f}"


DM_TEXT = ("Diebold–Mariano test: Newey–West long-run variance with bandwidth h−1, "
           + ("Harvey–Leybourne–Newbold correction and t(P−1) critical values."
              if cfg.DM_HLN else "N(0,1) critical values, as in the course (Lecture 12)."))


def mean_table(mb: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    models = mb[~mb.index.str.contains(" vs ")]
    pairs = mb[mb.index.str.contains(" vs ")]
    t = pd.DataFrame({
        "RMSE (bp)": models["RMSE"].round(3),
        "MAE (bp)": models["MAE"].round(3),
        "Theil U (RMSE ratio)": models["RMSE ratio (Theil U)"].round(4),
        "DM vs RW": models["DM (SE) vs RW"].map(num),
        "DM p": models["DM (SE) p"].map(pval),
        "Clark–West p (1-sided)": models["CW p (1-sided)"].map(pval),
        "Hit rate": models["Hit rate"].map(lambda x: "–" if pd.isna(x) else f"{x:.0%}"),
    }, index=models.index).rename(index=label)
    t.loc["Random walk", ["DM vs RW", "DM p", "Clark–West p (1-sided)", "Hit rate"]] = ["benchmark", "", "", ""]
    p = pd.DataFrame({"DM statistic": pairs["DM (SE) vs RW"].map(num),
                      "p-value": pairs["DM (SE) p"].map(pval)}).rename(index=label)
    return t, p


def var_table(vb: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    models = vb[~vb.index.str.contains(" vs ")]
    pairs = vb[vb.index.str.contains(" vs ")]
    t = pd.DataFrame({
        "QLIKE": models["QLIKE"].round(4),
        "QLIKE diff vs benchmark": models["QLIKE diff"].round(4),
        "DM (QLIKE)": models["DM (QLIKE)"].map(num),
        "DM (QLIKE) p": models["DM (QLIKE) p"].map(pval),
        "RMSE on variance": models["RMSE (var)"].round(2),
        "RMSE ratio": models["RMSE ratio"].round(4),
        "DM (SE) p": models["DM (SE) p"].map(pval),
    }, index=models.index)
    t.index = [label(m) + (" (appendix)" if m in cfg.VAR_EXTENSIONS else "") for m in models.index]
    t.loc["Constant variance", ["DM (QLIKE)", "DM (QLIKE) p", "DM (SE) p"]] = ["benchmark", "", ""]
    p = pd.DataFrame({"DM (QLIKE)": pairs["DM (QLIKE)"].map(num), "p-value": pairs["DM (QLIKE) p"].map(pval)}
                     ).rename(index=label)
    return t, p


def verdict_mean(mb: pd.DataFrame, m: str) -> str:
    u, p, cw = mb.at[m, "RMSE ratio (Theil U)"], mb.at[m, "DM (SE) p"], mb.at[m, "CW p (1-sided)"]
    if abs(u - 1) < 0.0005:
        return (f"**{label(m)} ties with the random walk:** Theil U {u:.4f} (DM p {pval(p)}). "
                "Its forecasts add nothing over predicting no change.")
    if u < 1:
        if p < 0.05 and cw < 0.05:
            sig = "**significant** by both Diebold–Mariano and Clark–West"
        elif cw < 0.05:
            sig = ("**significant by Clark–West** (the right test when the model nests the random walk) but "
                   "**not by Diebold–Mariano**, which is conservative for nested models")
        elif p < 0.05:
            sig = "significant by Diebold–Mariano but not by Clark–West"
        else:
            sig = "**not significant** by either test"
        return (f"**{label(m)} beats the random walk:** RMSE {1 - u:.1%} lower (Theil U {u:.3f}); "
                f"DM p {pval(p)}, Clark–West p {pval(cw)}. The gain is {sig}.")
    return (f"**{label(m)} loses to the random walk:** RMSE {u - 1:.1%} higher (Theil U {u:.3f}; DM p {pval(p)}). "
            "Its forecasts add nothing over predicting no change.")


def verdict_var(vb: pd.DataFrame, m: str) -> str:
    d, p = vb.at[m, "QLIKE diff"], vb.at[m, "DM (QLIKE) p"]
    side = "beats" if d < 0 else "loses to"
    sig = "significant" if p < 0.05 else "not significant"
    return f"**{label(m)} {side} the constant variance** on QLIKE (difference {d:+.3f}, DM p {pval(p)}: **{sig}**)."


def line_fig(title: str, ytitle: str, height: int = 360) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(title=title, yaxis_title=ytitle, height=height, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0), hovermode="x unified")
    return fig


# =============================================================================== app shell
RUNS = find_runs()
if not RUNS:
    st.error("No forecasts found in `outputs/`. Run `python reproduce.py` in this folder first, then reload.")
    st.stop()
try:
    DF = load_dataset()
except Exception as exc:                                         # missing or invalid data file
    st.error(f"Could not load `data/bund_dataset.csv`: {exc}")
    st.stop()
MAIN = str(OUT) if str(OUT) in RUNS.values() else next(iter(RUNS.values()))
R_MAIN = split_of(MAIN, len(DF))

st.title("☀️ Follow the Sun: the Bund forecasting horserace")
st.caption("Daily change in the German 10-year Bund yield, 2012–2026. Every forecast is made at 07:00 Dublin "
           "time, once the overnight news from New York is in, and is genuinely out of sample.")
tab_play, tab_analyst, tab_data = st.tabs(["🎮 Play", "📊 Analyst", "🗂️ Data"])


# =============================================================================== PLAY
def new_game(name: str, rounds: int, mode: str) -> None:
    fc, _ = load_run(MAIN, cfg.GAME_SCHEME, cfg.GAME_H)
    st.session_state.g = {"name": name.strip()[:20] or "Anonymous", "rounds": rounds, "mode": mode,
                          "origins": game.draw_origins(fc.index, rounds), "i": 0, "results": [],
                          "phase": "call", "saved": False}


def save_leaderboard(g: dict, mean_tab: pd.DataFrame, reg_tab: pd.DataFrame) -> str | None:
    row = pd.DataFrame([{
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"), "name": g["name"], "mode": g["mode"],
        "rounds": g["rounds"], "your RMSE": round(mean_tab.at["You", "RMSE (bp)"], 3),
        "OLS RMSE": round(mean_tab.at["OLS", "RMSE (bp)"], 3),
        "random walk RMSE": round(mean_tab.at["Random walk", "RMSE (bp)"], 3),
        "ratio to random walk": round(mean_tab.at["You", "Ratio to random walk"], 4),
        "regime hits": int(reg_tab.at["You", "Hits"]),
    }])
    try:
        cfg.APP_DATA_DIR.mkdir(exist_ok=True)
        path = cfg.LEADERBOARD_PATH
        row.to_csv(path, mode="a", header=not path.exists(), index=False)
    except OSError as exc:
        return f"Could not save to the leaderboard ({exc})."
    return None


with tab_play:
    if (cfg.GAME_SCHEME, cfg.GAME_H) not in run_combos(MAIN):
        st.warning(f"The game needs the {cfg.GAME_SCHEME}, h = {cfg.GAME_H} forecasts. Run `python reproduce.py`.")
    else:
        fc_g, vf_g = load_run(MAIN, cfg.GAME_SCHEME, cfg.GAME_H)
        thr = game.regime_thresholds(DF[cfg.TARGET].iloc[:R_MAIN])
        q1, q2 = int(thr[0]), int(thr[1])
        regime_help = f"Calm: |Δy| ≤ {q1} bp · Normal: {q1 + 1}–{q2} bp · Stormy: ≥ {q2 + 1} bp"
        g = st.session_state.get("g")

        if g is None:
            st.subheader("You are a junior rates trader on a Dublin desk")
            st.markdown(
                f"Each round drops you at **07:00 on a real trading day** between {fc_g.index[0]:%B %Y} and "
                f"{fc_g.index[-1]:%B %Y}. You see the Bund yield up to yesterday and the **overnight dashboard**: "
                "what happened in New York after Europe closed. Call today's change in the 10-year Bund yield "
                "(from yesterday's noon fixing to today's) and how volatile the day will be, then see how the "
                "econometric models did on the same day.")
            st.info(f"Volatility regimes are the terciles of |Δy| in the estimation window: {regime_help}.")
            with st.form("setup"):
                c1, c2, c3 = st.columns(3)
                name = c1.text_input("Your name (for the leaderboard)", max_chars=20)
                rounds = c2.radio("Rounds", cfg.GAME_ROUNDS, horizontal=True,
                                  index=cfg.GAME_ROUNDS.index(cfg.GAME_DEFAULT_ROUNDS))
                mode = c3.radio("Mode", ["Standard", "Hard (chart only)"], horizontal=True,
                                help="Hard mode hides the overnight dashboard: you see only the price history, "
                                     "like ARIMA, which uses only the yield's own past.")
                if st.form_submit_button("Start game", type="primary"):
                    new_game(name, rounds, mode)
                    st.rerun()

        elif g["phase"] in ("call", "reveal"):
            origin = g["origins"][g["i"]]
            pos = DF.index.get_loc(origin)
            st.subheader(f"Round {g['i'] + 1} of {g['rounds']} · 07:00, {origin:%A %d %B %Y}")
            left, right = st.columns([3, 2])
            hist = DF.iloc[max(0, pos - cfg.GAME_HISTORY_DAYS):pos]
            fig = line_fig("Bund 10y yield up to yesterday's fixing", "%", height=320)
            fig.add_scatter(x=hist.index, y=hist[cfg.LEVEL], mode="lines", name="10y yield",
                            line=dict(color=COLORS["ols"]))
            left.plotly_chart(fig, key=f"hist_{g['i']}")
            row = DF.iloc[pos]
            with right:
                st.markdown(f"**Yesterday's Bund change:** {bp(DF[cfg.TARGET].iloc[pos - 1])}")
                if g["mode"] == "Standard":
                    st.markdown("**Overnight dashboard**")
                    m1, m2 = st.columns(2)
                    m1.metric("US 10y, overnight", bp(row["x1_d_ust10"]))
                    m2.metric("VIX, overnight", f"{row['x4_d_vix']:+.2f}")
                    m1.metric("Brent oil", f"{row['x5_dln_brent']:+.2f} %")
                    m2.metric("Bund 2y, yesterday", bp(row["x2_d_bund2y"]))
                    m1.metric("Euro sovereign spread, yesterday", f"{row['x3_d_spread']:+.1f} bp")
                    ecb = ("yesterday" if row[cfg.ECB] == 1 else "today" if row[cfg.ECB_MEETING] == 1 else "none")
                    m2.metric("ECB decision", ecb,
                              help="The Bundesbank fixes yields around noon and the ECB announces in the early "
                                   "afternoon, so a decision YESTERDAY moves TODAY's fixing; one today moves "
                                   "tomorrow's.")
                else:
                    st.caption("Hard mode: overnight dashboard hidden.")

            if g["phase"] == "call":
                with st.form(f"call_{g['i']}"):
                    c1, c2 = st.columns(2)
                    call = c1.slider("Your call: today's change (bp)", *cfg.GAME_CALL_RANGE, value=0, step=1)
                    reg = c2.radio("Volatility regime", cfg.REGIMES, index=1, horizontal=True, help=regime_help)
                    if st.form_submit_button("Lock in my call", type="primary"):
                        g["results"].append(game.score_round(call, reg, origin, fc_g, vf_g, thr))
                        g["phase"] = "reveal"
                        st.rerun()
            else:
                r = g["results"][-1]
                st.markdown(f"### Today the Bund moved **{bp(r['actual'])}** · regime **{r['true_regime']}**")
                c1, c2 = st.columns(2)
                calls = pd.DataFrame({"Call (bp)": pd.Series(r["calls"]).round(2),
                                      "Squared error": pd.Series(r["sq_err"]).round(2)})
                c1.dataframe(calls)
                regs = pd.DataFrame({"Regime call": pd.Series(r["regime_calls"]),
                                     "Correct": pd.Series(r["regime_hit"]).map({True: "✅", False: "❌"})})
                c2.dataframe(regs)
                probs = game.regime_probs(r["garch_sigma"] ** 2, thr)
                c2.caption(f"GARCH expected σ = {r['garch_sigma']:.1f} bp → P(Calm, Normal, Stormy) = "
                           + ", ".join(f"{p:.0%}" for p in probs))
                last = g["i"] + 1 == g["rounds"]
                if st.button("See final results" if last else "Next round →", type="primary"):
                    g["i"] += 1
                    g["phase"] = "done" if last else "call"
                    st.rerun()
            st.progress(len(g["results"]) / g["rounds"])

        else:                                                     # phase == "done"
            mean_tab, reg_tab = game.game_summary(g["results"])
            st.subheader(f"Final results, {g['name']}")
            c1, c2 = st.columns(2)
            c1.markdown("**Mean call** (lower RMSE is better)")
            c1.dataframe(mean_tab.round(3))
            c2.markdown("**Volatility regime**")
            c2.dataframe(reg_tab.assign(**{"Hit rate": reg_tab["Hit rate"].map("{:.0%}".format)}))

            st.markdown("#### Was it skill?")
            test = game.skill_test(g["results"])
            full_mb = load_table(MAIN, f"scoreboard_mean_{cfg.GAME_SCHEME}_h{cfg.GAME_H}")
            if test is None:
                st.write("The Diebold–Mariano test is not defined here (too few rounds, or your losses "
                         "were identical to the random walk's every round).")
            else:
                dm, p = test
                better = mean_tab.at["You", "RMSE (bp)"] < mean_tab.at["Random walk", "RMSE (bp)"]
                st.write(f"Diebold–Mariano test of you vs the random walk (small-sample HLN version, because a "
                         f"game has so few rounds): DM = {dm:.2f}, p = {pval(p)}. "
                         + ("You beat it, **and the difference is significant**." if better and p < 0.05 else
                            "You beat it, but the difference is **not significant**." if better else
                            "The random walk beat you."))
            if full_mb is not None:
                chance = game.chance_of_passing(full_mb.at["ols", "DM (SE) vs RW"], len(fc_g), g["rounds"])
                st.info(f"Even OLS, whose edge over the random walk is clear over {len(fc_g)} forecasts, "
                        f"would pass this test in only about **{chance:.0%}** of {g['rounds']}-round games. "
                        "Proving forecasting skill takes hundreds of forecasts, which is why the Analyst tab "
                        "uses the full evaluation window.")

            if not g["saved"]:
                err = save_leaderboard(g, mean_tab, reg_tab)
                g["saved"] = True
                if err:
                    st.warning(err)
            if cfg.LEADERBOARD_PATH.exists():
                try:
                    lb = pd.read_csv(cfg.LEADERBOARD_PATH).sort_values("ratio to random walk").head(10)
                    st.markdown("#### Leaderboard (ratio to random walk, lower is better)")
                    st.dataframe(lb, hide_index=True)
                except (OSError, pd.errors.ParserError, KeyError):
                    st.caption("Leaderboard file unreadable; it will be recreated by the next game.")
            if st.button("Play again", type="primary"):
                del st.session_state["g"]
                st.rerun()


# =============================================================================== ANALYST
with tab_analyst:
    labels = list(RUNS)
    if len(labels) > 1:
        run_label = st.selectbox(
            "Evaluation split (each run re-selects every model on its own estimation window)", labels,
            index=list(RUNS.values()).index(MAIN),
            help="Extra splits come from `python reproduce.py --eval-share 0.2 --out outputs/eval20` (and 0.3).")
    else:
        run_label = labels[0]
        st.caption(f"Run: {run_label}. For other evaluation splits run "
                   "`python reproduce.py --eval-share 0.2 --out outputs/eval20` (and 0.3).")
    run = RUNS[run_label]
    combos = run_combos(run)

    c1, c2, c3 = st.columns([1, 1, 3])
    schemes = [s for s in cfg.SCHEMES if any(c[0] == s for c in combos)]
    scheme = c1.radio("Window scheme", schemes, horizontal=True,
                      help="Rolling: re-estimated on a fixed-length window of the most recent days (0.5T). "
                           "Recursive: expanding window from 2012.")
    horizons = [h for h in cfg.HORIZONS if (scheme, h) in combos]
    h = c2.radio("Horizon (days)", horizons, horizontal=True,
                 help="h = 5 forecasts the cumulative change over the next five trading days.")

    fc_a, vf_a = load_run(run, scheme, h)
    n_max = len(fc_a)
    n_min = min(cfg.APP_MIN_EVAL_ORIGINS, n_max)
    # keep the user's window when run, scheme or horizon change; at the full window, stay at the full window
    if "n_eval" not in st.session_state or st.session_state.n_eval == st.session_state.get("n_eval_max"):
        st.session_state.n_eval = n_max
    st.session_state.n_eval_max = n_max
    st.session_state.n_eval = int(min(max(st.session_state.n_eval, n_min), n_max))
    n_eval = c3.slider("Evaluation window: number of most recent forecasts", n_min, n_max, key="n_eval", step=1,
                       help=f"Between {n_min} (the brief's minimum) and {n_max} (this run's full evaluation "
                            "window). Every window is out of sample: the models were specified on earlier data.")
    start, end = fc_a.index[-n_eval], fc_a.index[-1]
    st.caption(f"Evaluating {n_eval} forecasts from {start:%d %b %Y} to {end:%d %b %Y} "
               f"({n_eval / len(DF):.0%} of the sample).")

    mb, vb, cum, rd = scoreboards(run, scheme, h, n_eval)
    if n_eval == n_max:
        ok = [matches_reproduce(mb, run, f"scoreboard_mean_{scheme}_h{h}"),
              matches_reproduce(vb, run, f"scoreboard_var_{scheme}_h{h}")]
        if all(ok):
            st.success(f"✓ Identical to `reproduce.py` (scoreboard_mean_{scheme}_h{h}.csv and "
                       f"scoreboard_var_{scheme}_h{h}.csv).")
        elif False in ok:
            st.warning("These numbers differ from the saved reproduce.py output in this folder. "
                       "Rerun `python reproduce.py` (the outputs may come from an older version of the code).")

    st.markdown("### Race 1: the conditional mean")
    k = st.columns(4)
    for col, m in zip(k, ("ols", "ols_arx", "arima", "arima_garch")):
        u = mb.at[m, "RMSE ratio (Theil U)"]
        col.metric(f"{label(m)}: Theil U", f"{u:.3f}", f"{(1 - u):+.1%} vs RW", delta_color="normal",
                   help="RMSE relative to the random walk. Below 1 = better than predicting no change.")
    st.markdown(verdict_mean(mb, "ols") + "  \n" + verdict_mean(mb, "arima"))
    t, p = mean_table(mb)
    st.dataframe(t)
    st.caption(DM_TEXT + " DM on squared errors; negative = the model beats the random walk. Clark–West is the "
               "right test when the model nests the random walk (OLS and ARIMA do). Hit rate: share of days with "
               "the right sign, days without a move excluded.")
    st.markdown("**Head-to-head** (negative DM = first model better)")
    st.dataframe(p)

    show = st.select_slider("Days shown in the forecast plots", [60, 120, 250, "all"], value=120)
    models = st.multiselect("Models in the forecast plot", list(cfg.MEAN_MODELS) + ["rw"], ["ols", "arima"],
                            format_func=label)
    sub = fc_a.iloc[-n_eval:] if show == "all" else fc_a.iloc[-n_eval:].iloc[-show:]
    fig = line_fig(f"Forecasts vs actual {'5-day' if h == 5 else 'daily'} change", "bp")
    fig.add_scatter(x=sub.index, y=sub["actual"], name="Actual", line=dict(color="#bbbbbb", width=1))
    for m in models:
        fig.add_scatter(x=sub.index, y=sub[m], name=label(m), line=dict(color=COLORS.get(m), width=1.6))
    st.plotly_chart(fig)

    fig = line_fig("Who is winning? Cumulative squared-error gain over the random walk (rising = model winning)",
                   "cumulative bp²")
    for m in cfg.MEAN_MODELS:
        fig.add_scatter(x=cum.index, y=cum[f"mean_{m}"], name=label(m), line=dict(color=COLORS.get(m)))
    fig.add_hline(y=0, line=dict(color="black", width=0.8))
    st.plotly_chart(fig)

    st.markdown("### Race 2: the conditional variance")
    k = st.columns(len(VAR_ALL))
    for col, m in zip(k, VAR_ALL):
        d = vb.at[m, "QLIKE diff"]
        tag = " (appendix)" if m in cfg.VAR_EXTENSIONS else ""
        col.metric(f"{label(m)}{tag}: QLIKE diff", f"{d:+.3f}", "better" if d < 0 else "worse",
                   delta_color="normal" if d < 0 else "inverse",
                   help="Mean QLIKE minus the constant-variance benchmark's. Negative = better variance forecast.")
    lines = [verdict_var(vb, m) for m in cfg.VAR_MODELS]
    if "garch vs ewma" in vb.index:
        p_ge = vb.at["garch vs ewma", "DM (QLIKE) p"]
        lines.append(f"GARCH vs EWMA head-to-head: DM p {pval(p_ge)}, "
                     + ("a significant difference." if p_ge < 0.05 else "no significant difference."))
    st.markdown("  \n".join(lines))
    t, p = var_table(vb)
    st.dataframe(t)
    st.caption("QLIKE (Patton, 2011) = ln σ̂² + Δy²/σ̂², robust to the noise in the squared-change proxy. "
               "DM tests on QLIKE and on squared errors of the variance. GARCH-X (ECB dummy in the variance) is an "
               "appendix extension.")
    st.dataframe(p)

    subv = vf_a.iloc[-n_eval:] if show == "all" else vf_a.iloc[-n_eval:].iloc[-show:]
    fig = line_fig("Volatility forecasts (σ̂, bp) vs absolute actual change", "bp")
    fig.add_scatter(x=subv.index, y=np.sqrt(subv["proxy"]), name="|Actual change|",
                    line=dict(color="#cccccc", width=1))
    for m in ("garch", "ewma", "const_var"):
        if m in subv:
            fig.add_scatter(x=subv.index, y=np.sqrt(subv[m]), name=label(m),
                            line=dict(color=COLORS.get(m), width=1.6))
    st.plotly_chart(fig)

    fig = line_fig("Cumulative QLIKE gain over the constant variance (rising = model winning)", "cumulative QLIKE")
    for m in VAR_ALL:
        if f"var_{m}" in cum:
            fig.add_scatter(x=cum.index, y=cum[f"var_{m}"], name=label(m), line=dict(color=COLORS.get(m)))
    fig.add_hline(y=0, line=dict(color="black", width=0.8))
    st.plotly_chart(fig)

    if rd is not None:
        with st.expander("Days after ECB decisions vs other days (h = 1, descriptive)"):
            cols = [c for c in ("n days", "RMSE rw", "RMSE ols", "RMSE ols_arx", "QLIKE const_var",
                                "QLIKE garch", "QLIKE ewma") if c in rd]
            st.dataframe(rd[cols].round(3))
            st.caption("ECB decisions are announced after the Bundesbank's noon fixing, so they move the next "
                       "day's yield. Overnight US news cannot anticipate them, so OLS's edge should shrink on those "
                       "days. Few days, so descriptive only.")


# =============================================================================== DATA
with tab_data:
    eval_start = DF.index[R_MAIN]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=("German 10-year Bund yield (%)", "Daily change Δy (bp)"))
    fig.add_scatter(x=DF.index, y=DF[cfg.LEVEL], name="10y yield", line=dict(color=COLORS["ols"]), row=1, col=1)
    fig.add_bar(x=DF.index, y=DF[cfg.TARGET], name="Δy", marker_color=COLORS["rw"], row=2, col=1)
    fig.add_vrect(x0=eval_start, x1=DF.index[-1], fillcolor="orange", opacity=0.12, line_width=0,
                  annotation_text="evaluation window (main run)", annotation_position="top left")
    fig.update_layout(height=520, showlegend=False, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig)
    st.caption(f"Main run: estimation window {DF.index[0]:%d %b %Y} – {DF.index[R_MAIN - 1]:%d %b %Y} "
               f"({R_MAIN} days); evaluation window {eval_start:%d %b %Y} – {DF.index[-1]:%d %b %Y} "
               f"({len(DF) - R_MAIN} days).")

    tables = [("s2_descriptives", "Descriptive statistics (estimation window)"),
              ("s3_unit_root", "Stationarity: ADF (H0 unit root) and KPSS (H0 stationary)"),
              ("s4_correlations", "Correlations between the regressors"),
              ("s4_vif", "Collinearity: variance inflation factors"),
              ("s1_timing_check", "Timing check: x2 correlates with the previous row's Δy, so it is yesterday's move")]
    for name, title in tables:
        tab = load_table(MAIN, name)
        if tab is not None:
            st.markdown(f"**{title}**")
            st.dataframe(tab.round(4))
    sources = cfg.ROOT / "data" / "SOURCES.md"
    if sources.exists():
        with st.expander("Data sources"):
            st.markdown(sources.read_text(encoding="utf-8"))
