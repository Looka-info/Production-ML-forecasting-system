"""Security hardening regression tests."""

import pytest
from pydantic import ValidationError

from demandcast.api.schemas import ForecastRequest, WeeklyDemandItem


def _item(demand=1.0):
    return WeeklyDemandItem(week_start="2011-09-05", demand=demand)


def test_history_length_capped():
    with pytest.raises(ValidationError):
        ForecastRequest(series_id="85123A", history=[_item()] * 521)


def test_demand_must_be_finite_and_bounded():
    for bad in (float("inf"), float("nan"), 2_000_000_000.0):
        with pytest.raises(ValidationError):
            _item(bad)
