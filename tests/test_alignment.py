"""Guards against the most dangerous bug in the project: look-ahead or a double lag.

Row t of the dataset must hold only information known at 07:00 Dublin time on day t.
If someone re-lags the regressors (an extra .shift(1)) or accidentally uses same-day
values, these tests fail.
"""

import numpy as np
from pandas.tseries.holiday import USFederalHolidayCalendar


def test_target_is_first_difference_of_level(data):
    implied = (data["y10"].diff() * 100).round(6)
    assert np.allclose(implied.iloc[1:], data["dy_bp"].iloc[1:])


def test_no_missing_values_and_sorted_unique_dates(data):
    assert not data.isna().any().any()
    assert data.index.is_monotonic_increasing and data.index.is_unique


def test_bund_2y_is_yesterdays_move(data):
    """Row t holds the 2y change of day t-1: ~0 correlation with the same row's dy,
    strong correlation with the previous row's dy (same-day 2y/10y co-movement)."""
    same_row = data["dy_bp"].corr(data["x2_d_bund2y"])
    previous_row = data["dy_bp"].shift(1).corr(data["x2_d_bund2y"])
    assert abs(same_row) < 0.10
    assert previous_row > 0.50


def test_us_move_is_zero_after_us_holidays(data):
    """US closed on day d (Bund open) -> nothing new overnight -> x1 = 0 on the next Bund row.
    A few 'observed' federal holidays (e.g. Veterans Day on a Friday) are bond-market trading
    days, so we require at least 95%, not 100%."""
    idx = data.index
    holidays = USFederalHolidayCalendar().holidays(idx[0], idx[-1])
    nxt = [idx.get_loc(d) + 1 for d in holidays if d.day_of_week < 5 and d in idx]
    nxt = [i for i in nxt if i < len(idx)]
    share_zero = (data["x1_d_ust10"].iloc[nxt] == 0).mean()
    assert len(nxt) > 100
    assert share_zero >= 0.95


def test_overnight_us_move_is_not_same_day(data):
    """x1 on row t must not be the US move of day t itself. The US move of day t appears on
    row t+1, so its correlation with dy_t (contemporaneous) shows up as corr(dy_t, x1_{t+1})."""
    contemporaneous = data["dy_bp"].corr(data["x1_d_ust10"].shift(-1))
    assert 0.1 < contemporaneous < 0.6
