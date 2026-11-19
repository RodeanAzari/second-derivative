"""Custom transforms: hand-computed fixtures and no look-ahead."""

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from second_derivative.indicators import custom
from second_derivative.indicators.transforms import CUSTOM


def monthly(values: Sequence[float], start: str = "2000-01-01") -> pd.Series:
    return pd.Series(
        values, index=pd.date_range(start, periods=len(values), freq="MS"), dtype=float
    )


def test_customs_are_registered() -> None:
    assert {"uninversion", "annualised_3m_minus_yoy", "excess_cape_yield"} <= set(CUSTOM)


def test_uninversion_needs_three_months_inverted_within_a_year() -> None:
    zero = monthly([0.0] * 24)
    # Inverted Mar-Jun (four months), positive from July.
    x = monthly([1, 1, -1, -1, -1, -1, 1, 1, -1, 1] + [1] * 14)
    out = custom.uninversion(x, zero, 91, 365)
    assert out.tolist()[:10] == [0, 0, 0, 0, 0, 0, 1, 1, 0, 1]
    # Inverted days in the trailing year, counted from the next observation: on 2001-05-01,
    # May and June 2000 (61) plus September (30) = 91, enough; on 2001-06-01 only 60 remain.
    assert out.loc["2001-05-01"] == 1.0
    assert out.loc["2001-06-01"] == 0.0
    # Two inverted months (about 60 days) are not enough.
    short = monthly([1, -1, -1, 1, 1])
    assert custom.uninversion(short, monthly([0.0] * 5), 91, 365).sum() == 0.0


def test_annualised_3m_minus_yoy() -> None:
    # Prices flat for a year, then up 1% a month: 3m annualised 12.6%, yoy over 365 days.
    x = monthly([100.0] * 13 + [101.0, 102.01, 103.0301])
    out = custom.annualised_3m_minus_yoy(x)
    last = out.iloc[-1]
    assert last == pytest.approx(1.030301**4 - 1 - (103.0301 / 100 - 1))
    assert out.iloc[12] == pytest.approx(0.0)  # flat: 0 - 0
    assert np.isnan(out.iloc[11])  # no year of history yet


def test_excess_cape_yield() -> None:
    n = 125
    cape = monthly([25.0] * n)
    gs10 = monthly([5.0] * n)
    cpi = monthly([100.0 * 1.02 ** (i / 12) for i in range(n)])  # 2% a year
    out = custom.excess_cape_yield(cape, gs10, cpi)
    assert out.iloc[:120].isna().all()  # needs ten years of CPI
    # 100 / 25 = 4%; real rate 5% - 2% = 3%; ECY 1%.
    assert out.iloc[-1] == pytest.approx(1.0, abs=1e-6)


CASES: dict[str, Callable[[pd.Series], pd.Series]] = {
    "uninversion": lambda x: custom.uninversion(x - 50.0, x.iloc[::2] * 0.0, 20, 120),
    "annualised": custom.annualised_3m_minus_yoy,
    "ecy": lambda x: custom.excess_cape_yield(x, x / 10.0, x.cumsum()),
}


@settings(max_examples=60, deadline=None)
@given(
    values=st.lists(st.floats(1.0, 100.0), min_size=5, max_size=80),
    gaps=st.lists(st.integers(1, 120), min_size=80, max_size=80),
    cut=st.integers(1, 79),
    name=st.sampled_from(sorted(CASES)),
)
def test_no_custom_looks_ahead(values: list[float], gaps: list[int], cut: int, name: str) -> None:
    dates = pd.Timestamp("1950-01-01") + pd.to_timedelta(np.cumsum(gaps[: len(values)]), "D")
    x = pd.Series(values, index=pd.DatetimeIndex(dates), dtype=float)
    cut = min(cut, len(x) - 1)
    np.testing.assert_allclose(
        CASES[name](x.iloc[: cut + 1]).to_numpy(dtype=float),
        CASES[name](x).iloc[: cut + 1].to_numpy(dtype=float),
        rtol=1e-9,
    )
