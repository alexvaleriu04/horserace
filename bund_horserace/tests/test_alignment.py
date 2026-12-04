"""Guards against the most dangerous bug in a forecasting project: look-ahead, or a double lag.

Row t of the dataset must hold only information known at 07:00 Dublin time on day t
(CLAUDE.md rule 1). If someone re-lags the regressors or uses same-day values, these tests fail.

    python -m pytest -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from pandas.tseries.holiday import USFederalHolidayCalendar

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg      # noqa: E402
import data_io            # noqa: E402


@pytest.fixture(scope="module")
def data():
    return data_io.load_data()


def test_target_is_first_difference_of_level(data):
    implied = (data[cfg.LEVEL].diff() * 100).round(6)
    assert np.allclose(implied.iloc[1:], data[cfg.TARGET].iloc[1:])


def test_bund_2y_is_yesterdays_move(data):
    """Row t holds the 2y change of day t-1: ~0 correlation with the same row's dy,
    strong correlation with the previous row's dy (same-day 2y/10y co-movement)."""
    assert abs(data[cfg.TARGET].corr(data["x2_d_bund2y"])) < 0.10
    assert data[cfg.TARGET].shift(1).corr(data["x2_d_bund2y"]) > 0.50


def test_us_move_is_zero_after_us_holidays(data):
    """US closed on day d (Bund open) -> no overnight US news -> x1 = 0 on the next Bund row.
    A few 'observed' federal holidays are bond-market trading days, so require >= 95%."""
    idx = data.index
    hol = USFederalHolidayCalendar().holidays(idx[0], idx[-1])
    nxt = [idx.get_loc(d) + 1 for d in hol if d.day_of_week < 5 and d in idx]
    nxt = [i for i in nxt if i < len(idx)]
    assert len(nxt) > 100
    assert (data["x1_d_ust10"].iloc[nxt] == 0).mean() >= 0.95


def test_ecb_dummy_is_the_day_after_the_meeting(data):
    """The model dummy is the raw meeting dummy moved one Bund day later (noon fixing, CLAUDE.md section 4)."""
    expected = data[cfg.ECB_MEETING].shift(1).fillna(0)
    assert (data[cfg.ECB] == expected).all()
    assert data[cfg.ECB].sum() == data[cfg.ECB_MEETING].iloc[:-1].sum()
