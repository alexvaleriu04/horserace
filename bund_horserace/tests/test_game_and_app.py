"""Tests for the game logic (game.py) and an end-to-end smoke test of the Streamlit app.

    python -m pytest -q          (run python reproduce.py first: the app tests read outputs/)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config as cfg      # noqa: E402
import data_io            # noqa: E402
import game               # noqa: E402

HAVE_OUTPUTS = (cfg.OUTPUT_DIR / "forecasts_mean_rolling_h1.csv").exists()


@pytest.fixture(scope="module")
def est_dy():
    df = data_io.load_data()
    return df[cfg.TARGET].iloc[: data_io.split_point(len(df))]


def test_regime_thresholds_use_estimation_window_only(est_dy):
    thr = game.regime_thresholds(est_dy)
    assert thr == (1.0, 3.0)                  # whole-bp data: Calm <= 1, Normal 2-3, Stormy >= 4
    shares = game.regime_shares(est_dy, thr)
    assert shares.sum() == pytest.approx(1.0)
    assert (shares > 0.25).all()              # roughly terciles despite ties


def test_regime_probs_sum_to_one_and_move_with_sigma():
    thr = (1.0, 3.0)
    for s2 in (1.0, 10.0, 100.0):
        assert game.regime_probs(s2, thr).sum() == pytest.approx(1.0)
    assert game.model_regime(0.5, thr) == "Calm"
    assert game.model_regime(200.0, thr) == "Stormy"


def test_draw_origins_unique_sorted_and_validated():
    dates = pd.bdate_range("2023-01-02", periods=50)
    picks = game.draw_origins(dates, 10, seed=1)
    assert len(set(picks)) == 10 and picks == sorted(picks)
    with pytest.raises(ValueError):
        game.draw_origins(dates, 51)


def test_chance_of_passing_is_small_for_short_games():
    # OLS's full-sample DM statistic is about -6.7 over 945 forecasts
    assert game.chance_of_passing(-6.67, 945, 10) < 0.10
    assert game.chance_of_passing(-6.67, 945, 20) < game.chance_of_passing(-6.67, 945, 945)


def test_skill_test_undefined_when_identical_to_random_walk():
    results = [{"sq_err": {"You": 4.0, "Random walk": 4.0}} for _ in range(5)]
    assert game.skill_test(results) is None


@pytest.mark.skipif(not HAVE_OUTPUTS, reason="run python reproduce.py first")
def test_score_round_uses_saved_forecasts():
    fc = pd.read_csv(cfg.OUTPUT_DIR / "forecasts_mean_rolling_h1.csv", index_col="date", parse_dates=True)
    vf = pd.read_csv(cfg.OUTPUT_DIR / "forecasts_var_rolling_h1.csv", index_col="date", parse_dates=True)
    t = fc.index[0]
    r = game.score_round(0, "Normal", t, fc, vf, (1.0, 3.0))
    assert r["sq_err"]["Random walk"] == pytest.approx(fc.at[t, "actual"] ** 2)
    assert r["sq_err"]["You"] == r["sq_err"]["Random walk"]          # calling 0 = random walk


@pytest.mark.skipif(not HAVE_OUTPUTS, reason="run python reproduce.py first")
def test_app_runs_and_matches_reproduce():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert any("Identical to `reproduce.py`" in s.value for s in at.success)
    # shrink the evaluation window to the minimum: must still run
    at.slider[0].set_value(cfg.APP_MIN_EVAL_ORIGINS).run()
    assert not at.exception
