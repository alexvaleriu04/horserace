"""The fake forecasts must satisfy the contract, and the contract must catch broken tables."""

import pandas as pd
import pytest

from contract import COLUMNS, SPEC_SHARE, eval_slice, validate_forecasts
from fake_forecasts import make_fake_forecasts


@pytest.fixture(scope="module")
def fc(data):
    return make_fake_forecasts(data)


def test_fake_forecasts_pass_contract(fc):
    assert list(fc.columns) == COLUMNS
    assert fc.attrs.get("fake") is True


def test_forecasts_start_after_spec_sample(fc, data):
    first_origin = data.index[int(round(len(data) * SPEC_SHARE))]
    assert fc["origin"].min() == first_origin


def test_h5_realised_is_five_day_sum(fc, data):
    row = fc[(fc.race == "mean") & (fc.model == "RW") & (fc.h == 5) & (fc.scheme == "rolling")].iloc[0]
    pos = data.index.get_loc(row["origin"])
    assert row["realised"] == pytest.approx(data["dy_bp"].iloc[pos:pos + 5].sum())
    assert row["target_date"] == data.index[pos + 4]


def test_eval_slice_lengths(fc, data):
    one = fc[(fc.race == "mean") & (fc.model == "RW") & (fc.h == 1) & (fc.scheme == "rolling")]
    for share in (0.20, 0.25, 0.30):
        assert len(eval_slice(one, data.index, share)) == int(round(len(data) * share))
    with pytest.raises(ValueError):
        eval_slice(one, data.index, 0.40)


def test_contract_rejects_broken_tables(fc):
    with pytest.raises(ValueError, match="missing columns"):
        validate_forecasts(fc.drop(columns="realised"))
    bad = fc.copy()
    bad.loc[bad.race == "var", "forecast"] = 0.0
    with pytest.raises(ValueError, match="> 0"):
        validate_forecasts(bad)
    with pytest.raises(ValueError, match="benchmark"):
        validate_forecasts(fc[fc.model != "RW"])
