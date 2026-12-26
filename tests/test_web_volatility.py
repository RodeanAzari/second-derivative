"""The Volatility pages (spec/20.6-20.8), on made-up readings logged the way the daily job does."""

import json
import re
from collections.abc import Iterator
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from second_derivative import livelog
from second_derivative.errors import DataError
from second_derivative.volatility import daily as vd
from second_derivative.volatility import implied as vi
from second_derivative.volatility import touch as vt
from second_derivative.web import build, volatility
from second_derivative.web.app import create_app
from test_web import write_app

AS_OF = date(2011, 6, 1)
IMPLIED = {9: 14.0, 30: 20.0, 93: 22.0}


def reading(as_of: date, forecast: float = 16.0, option: bool = True) -> vd.Reading:
    var = (forecast / 100) ** 2
    names = {9: "cboe:VIX9D", 30: "cboe:VIX", 93: "cboe:VIX3M"}
    windows = [
        vi.WindowOutlook(
            d, "vol_implied", var, None if d == 93 else var / 2, None if d == 93 else var * 2,
            True, vi.ImpliedReading(names[d], as_of, IMPLIED[d], False), {}, d != 93,
        )
        for d in (9, 30, 93)
    ]  # fmt: skip
    model = vt.option_surface(dict.fromkeys((9, 30, 93), forecast), as_of)
    return vd.Reading(as_of, date(2000, 1, 1), windows, model,
                      vt.option_surface(IMPLIED, as_of) if option else None)  # fmt: skip


def log(data_dir: Path, r: vd.Reading, old_form: bool = False) -> None:
    """Log `r` as the daily job does; `old_form` as the log's first entry was written."""
    sha = vd.save_surfaces(vd.surface_path(data_dir, r.as_of), r)
    payload = vd.payload(r, sha)
    if old_form:
        for w in payload["windows"]:  # type: ignore[union-attr]
            del w["range_shown"]  # type: ignore[arg-type, union-attr]
    livelog.append(livelog.log_path(data_dir), vd.LIVE_KIND, r.as_of, payload,
                   datetime(2011, 6, 1, tzinfo=UTC), "test")  # fmt: skip


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("vol")
    write_app(out, 520)
    spx = build.read_frame(out / "prices.parquet")["spx"]
    waves = pd.DataFrame({f"{k}_{d}": 15.0 + np.sin(np.arange(len(spx)) / 40)
                          for k in ("implied", "realised") for d in (9, 30, 93)},
                         index=spx.index)  # fmt: skip
    build.write_frame(waves, out / build.VOLATILITY)
    log(out, reading(date(2011, 5, 31), 12.0), old_form=True)
    log(out, reading(AS_OF))
    return out


@pytest.fixture
def client(folder: Path) -> Iterator[TestClient]:
    with TestClient(create_app(folder, folder), base_url="http://127.0.0.1") as c:
        yield c


@pytest.fixture(scope="module")
def data(folder: Path) -> volatility.VolData:
    v = volatility.load(folder, folder, build.read_frame(folder / "prices.parquet")["spx"])
    assert v is not None
    return v


PATHS = ["/volatility", "/volatility/levels", "/volatility/levels?level=5&by=2011-08-01",
         "/volatility/levels?level=0", "/volatility/levels?level=-90",
         "/volatility/levels?by=2011-07-04", "/volatility/levels?by=1999-01-01"]  # fmt: skip


@pytest.mark.parametrize("path", PATHS)
def test_pages_answer_and_never_use_a_word_that_suggests_a_trade(
    client: TestClient, path: str
) -> None:
    r = client.get(path)
    assert r.status_code == 200
    text = re.sub(r"<[^>]+>", " ", r.text)
    assert [w for p in vi.BANNED for w in re.findall(p, text, re.IGNORECASE)] == []
    assert "nan" not in text.lower().split()
    assert "Not investment advice" in text
    assert not re.search(r"\sstyle=|<style|<script", r.text)


def test_the_outlook_shows_the_last_logged_reading(client: TestClient) -> None:
    text = client.get("/volatility").text
    assert "16.0" in text
    assert "11.3 to 22.6" in text  # 16 / sqrt(2), 16 * sqrt(2)
    assert "+4.0" in text  # 20 implied minus 16
    assert "withheld" in text
    assert "no tested skill" in text
    assert f"The last reading logged is from {AS_OF}" in text  # prices run on for months


def test_quantiles_are_those_of_the_distribution_behind_the_surface() -> None:
    # The option-priced surface is lognormal without drift: its quantiles are known exactly.
    s = vt.option_surface({9: 20.0, 30: 20.0, 93: 20.0}, AS_OF)
    got = volatility.quantiles(s, (0.1, 0.25, 0.75, 0.9))
    days = np.array([(d.date() - AS_OF).days for d in s.dates])
    sd = 0.20 * np.sqrt(days / 365)
    z = np.array([-1.2815516, -0.6744898, 0.6744898, 1.2815516])
    want = 100 * np.expm1(np.outer(sd, z))
    np.testing.assert_allclose(got[5:], want[5:], atol=0.12)
    wide = volatility.quantiles(vt.option_surface(dict.fromkeys((9, 30, 93), 90.0), AS_OF), (0.1,))
    assert np.isnan(wide[-1, 0])  # beyond the lowest level: unknown, not -25%


def test_the_calculator_reads_the_surface_and_moves_bad_input_into_range(
    data: volatility.VolData,
) -> None:
    on = date(2011, 7, 1)
    got = volatility.calculator(data, -5.0, "percent", on)
    mt, mf = vt.lookup(data.model, -5.0, on)
    assert data.option is not None
    ot, _ = vt.lookup(data.option, -5.0, on)
    assert got["touch"] == (volatility.chance(mt), volatility.chance(ot))
    assert got["finish"][0] == volatility.chance(mf)  # type: ignore[index]
    assert not got["notes"]
    same = volatility.calculator(data, data.close * 0.95, "points", on)
    assert same["touch"] == got["touch"]
    far = volatility.calculator(data, -90.0, "percent", on)
    assert far["level"] == "-25"
    assert "Levels run from" in str(far["notes"])
    holiday = volatility.calculator(data, -5.0, "percent", date(2011, 7, 4))
    assert holiday["by"] == on
    assert "2011-07-04 is not a trading day" in str(holiday["notes"])
    late = volatility.calculator(data, -5.0, "percent", date(2030, 1, 1))
    assert late["by"] == data.model.dates[-1].date()
    assert "outside the 93 days" in str(late["notes"])


def test_bad_queries_are_refused(client: TestClient) -> None:
    for q in ("level=nan", "level=inf", "level=x", "unit=euro", "by=soon"):
        assert client.get(f"/volatility/levels?{q}").status_code == 422


def test_a_chance_is_never_shown_as_certain_unless_it_is() -> None:
    assert volatility.chance(0.0) == "under 0.1%"
    assert volatility.chance(0.9999) == "over 99.9%"
    assert volatility.chance(1.0) == "100%"
    assert volatility.chance(0.043) == "4.3%"
    assert volatility.chance(0.43) == "43%"


def test_no_reading_yet_and_no_option_prices_are_said_plainly(tmp_path: Path) -> None:
    write_app(tmp_path, 520)
    with TestClient(create_app(tmp_path, tmp_path), base_url="http://127.0.0.1") as c:
        assert "No reading yet" in c.get("/volatility").text
        assert "No reading yet" in c.get("/volatility/levels").text
    log(tmp_path, reading(AS_OF, option=False))
    spx = build.read_frame(tmp_path / "prices.parquet")["spx"]
    build.write_frame(pd.DataFrame({"implied_30": spx, "realised_30": spx}),
                      tmp_path / build.VOLATILITY)  # fmt: skip
    v = volatility.load(tmp_path, tmp_path, spx)
    assert v is not None
    assert volatility.calculator(v, -5.0, "percent", None)["touch"][1] == "\u2013"  # type: ignore[index]


def test_a_surface_or_log_that_was_changed_is_not_shown(tmp_path: Path) -> None:
    log(tmp_path, reading(AS_OF))
    spx = pd.Series([1000.0], index=pd.DatetimeIndex([pd.Timestamp(AS_OF)]))
    path = vd.surface_path(tmp_path, AS_OF)
    vd.save_surfaces(path, reading(AS_OF, 30.0))
    with pytest.raises(DataError, match="differs from the one logged"):
        volatility.load(tmp_path, tmp_path, spx)
    file = livelog.log_path(tmp_path)
    entry = json.loads(file.read_text())
    entry["payload"]["windows"][0]["median_variance"] = 0.5
    file.write_text(json.dumps(entry) + "\n")
    with pytest.raises(DataError, match="does not match the chain"):
        volatility.load(tmp_path, tmp_path, spx)
