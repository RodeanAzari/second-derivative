"""Implied side, reduced (spec/20.6; 3d step 5): matching index, outlook text, banned words."""

import re
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest

from second_derivative.store.asof import write_observations
from second_derivative.store.schema import connect
from second_derivative.volatility import forecast as fc
from second_derivative.volatility import implied as vi
from second_derivative.volatility import report as vr
from second_derivative.volatility import touch as vt
from test_vol_forecast import CFG, _row
from test_vol_report import full_run  # noqa: F401  # fixture

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=UTC)


@pytest.fixture
def store():  # type: ignore[no-untyped-def]
    con = connect(":memory:")
    rows = [
        _row("cboe:VIX", "2005-03-01", "2005-03-01 18:00", 14.0),
        _row("cboe:VIX", "2015-03-02", "2015-03-02 18:00", 15.0),
        _row("cboe:VIX9D", "2015-03-02", "2015-03-02 18:00", 12.5),
        _row("cboe:VIX3M", "2015-02-20", "2015-02-20 18:00", 17.0),
    ]
    write_observations(con, pd.DataFrame(rows), NOW)
    return con


def test_matching_index_and_stand_in(store) -> None:  # type: ignore[no-untyped-def]
    # 2015-03-02: VIX9D exists; VIX3M is 10 days old, so the 30-day VIX stands in.
    nine = vi.matching_implied(store, date(2015, 3, 2), 9)
    assert nine == vi.ImpliedReading("cboe:VIX9D", date(2015, 3, 2), 12.5, stand_in=False)
    three = vi.matching_implied(store, date(2015, 3, 2), 93)
    assert three == vi.ImpliedReading("cboe:VIX", date(2015, 3, 2), 15.0, stand_in=True)
    # 2005: no VIX9D yet; the 30-day VIX is never a stand-in for itself.
    assert vi.matching_implied(store, date(2005, 3, 1), 9).stand_in  # type: ignore[union-attr]
    assert not vi.matching_implied(store, date(2005, 3, 1), 30).stand_in  # type: ignore[union-attr]
    # Published at 18:00: not known at the cutoff of the day before.
    assert vi.matching_implied(store, date(2005, 2, 28), 30) is None
    # Nothing in the last 5 days.
    assert vi.matching_implied(store, date(2005, 3, 7), 30) is None


def _windows() -> list[vi.WindowOutlook]:
    reading = vi.ImpliedReading("cboe:VIX9D", date(2015, 3, 2), 20.0, stand_in=False)
    return [
        vi.WindowOutlook(9, "vol_implied", 0.0256, 0.0144, 0.0484, True, reading,
                         {"vol_ewma": 0.01, "vol_har": float("nan")}),
        vi.WindowOutlook(93, "vol_implied", 0.04, None, None, True, None, {}),
    ]  # fmt: skip


def test_outlook_lines_by_hand() -> None:
    text = "\n".join(vi.outlook_lines(date(2015, 3, 2), date(2000, 1, 1), _windows()))
    # sqrt(0.0256) = 16%, range sqrt(0.0144) = 12% to sqrt(0.0484) = 22%; 20.0 - 16.0 = +4.0.
    assert "  9 days: forecast 16.0% (vol_implied (our forecast adds nothing" in text
    assert "80% range 12.0-22.0%" in text
    assert "implied VIX9D 20.0 on 2015-03-02; difference +4.0 points" in text
    assert "every rung: vol_ewma 10.0" in text
    assert "vol_har" not in text.split("every rung:")[1].split("\n")[0]  # NaN left out
    assert " 93 days: forecast 20.0%" in text
    assert "no 80% range" in text
    assert "implied: none known in the last 5 days" in text
    assert text.endswith(vi.PRICE_NOTE)


def _banned(text: str) -> list[str]:
    return [m.group(0) for p in vi.BANNED for m in re.finditer(p, text, flags=re.IGNORECASE)]


@pytest.mark.parametrize(
    "word",
    ["Sell", "selling", "buy", "write", "writes", "collect", "premium to harvest", "rich",
     "cheap", "overpriced", "underpriced", "edge", "opportunity", "opportunities"],
)  # fmt: skip
def test_banned_words_are_caught(word: str) -> None:
    """Positive control: the check finds every word of spec/20.1."""
    assert _banned(f"the options look {word} today")


def test_banned_words_absent_from_every_output(full_run: fc.WalkForward) -> None:  # noqa: F811
    assert not _banned("hedged, written, enriched, knowledge")  # words that only contain them
    outputs = ["\n".join(vi.outlook_lines(date(2015, 3, 2), date(2000, 1, 1), _windows()))]
    option = vt.option_surface({9: 18.0, 30: 20.0, 93: 22.0}, date(2015, 3, 2))
    outputs.append(
        "\n".join(
            [
                *vt.grid_lines(option, option),
                *vt.level_lines(option, option, -5.0, option.dates[5].date()),
            ]
        )
    )
    selections = {d: fc.select(full_run.forecasts[d], d) for d in CFG.windows_calendar_days}
    outputs.append(vr.build_report(full_run, selections, CFG, 1, NOW, "-", "abc1234"))
    committed = Path("reports/volatility_walkforward.md")
    assert committed.exists()
    outputs.append(committed.read_text(encoding="utf-8"))
    for text in outputs:
        assert _banned(text) == []


def test_label_and_withheld_range() -> None:
    windows = _windows()
    withheld = vi.WindowOutlook(
        93, "vol_implied", 0.04, None, None, True, None, {}, range_shown=False
    )
    text = "\n".join(vi.outlook_lines(date(2015, 3, 2), date(2000, 1, 1), [windows[0], withheld]))
    assert vi.IMPLIED_LABEL in text
    assert " 93 days: forecast 20.0%" in text
    assert "80% range not shown (unreliable at this window" in text
    assert _banned(text) == []
