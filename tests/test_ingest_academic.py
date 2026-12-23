"""Parsers for the research-file sources (wave 1, batch 4): layouts as the real files have them
(checked 2026-11-23), and loud failures when a layout changes."""

import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from second_derivative.errors import DataError
from second_derivative.ingest import academic


def _sheet(rows: list[list[object]]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_gpr_takes_the_historical_index_by_month() -> None:
    sheet = _sheet([
        ["month", "GPR", "GPRT", "GPRA", "GPRH"],
        [pd.Timestamp("1900-01-01"), np.nan, np.nan, np.nan, 87.9],
        [pd.Timestamp("1900-02-01"), np.nan, np.nan, np.nan, 86.6],
        ["Note: an index of 100 is the 1985-2019 average", None, None, None, None],
    ])  # fmt: skip
    s = academic.parse_gpr_sheet(sheet)["iacoviello:GPRH"]
    assert s.index.tolist() == [pd.Timestamp("1900-01-01"), pd.Timestamp("1900-02-01")]
    assert s.tolist() == [87.9, 86.6]
    with pytest.raises(DataError, match="GPRH"):
        academic.parse_gpr_sheet(sheet.drop(columns=4))


def test_tpu_monthly_sheet() -> None:
    sheet = _sheet([["DATE", "N7", "TPU_RAW", "TPU_SHARE", "TPU"],
                    ["1960-01-01", 40817, 74, 0.0018, 18.13],
                    ["1960-02-01", 37415, 43, 0.0011, 11.49]])  # fmt: skip
    s = academic.parse_tpu_sheet(sheet)["iacoviello:TPU"]
    assert s.to_dict() == {pd.Timestamp("1960-01-01"): 18.13, pd.Timestamp("1960-02-01"): 11.49}


def _ym_sheet(column: str) -> pd.DataFrame:
    return _sheet([
        ["Year", "Month", column, "Other"],
        [1985, 1, 11.3, 1.0],
        [1985, 2, 9.46, 2.0],
        ["Source: Baker, Bloom, Davis and Kost", None, None, None],
    ])  # fmt: skip


def test_emv_and_mpu_by_year_and_month_drop_the_source_note() -> None:
    emv = academic.parse_emv_sheet(_ym_sheet(academic.EMV_COLUMN))["epu:EMV"]
    assert emv.to_dict() == {pd.Timestamp("1985-01-01"): 11.3, pd.Timestamp("1985-02-01"): 9.46}
    mpu = academic.parse_mpu_sheet(_ym_sheet(academic.MPU_COLUMN))["epu:MPU"]
    assert len(mpu) == 2
    with pytest.raises(DataError, match="MPU"):
        academic.parse_mpu_sheet(_ym_sheet("BBD MPU Index Based on Access World News"))
    half = _ym_sheet(academic.EMV_COLUMN)
    half.iloc[2, 1] = None  # a year without a month
    with pytest.raises(DataError, match="without a month"):
        academic.parse_emv_sheet(half)
    swapped = _ym_sheet(academic.EMV_COLUMN)
    swapped.iloc[0, :2] = ["Month", "Year"]
    with pytest.raises(DataError, match="first columns"):
        academic.parse_emv_sheet(swapped)


def test_partisan_conflict_month_names() -> None:
    sheet = _sheet([["Year", "Month", "Partisan Conflict"],
                    [1981, "January", 68.9], [1981, "February", 64.9],
                    [None, None, None]])  # fmt: skip
    s = academic.parse_pci_sheet(sheet)["philly_fed:partisan_conflict"]
    assert s.to_dict() == {pd.Timestamp("1981-01-01"): 68.9, pd.Timestamp("1981-02-01"): 64.9}
    bad = sheet.copy()
    bad.iloc[2, 1] = "Febuary"
    with pytest.raises(DataError, match="month names"):
        academic.parse_pci_sheet(bad)


def test_jln_sheet_takes_the_one_month_horizon() -> None:
    sheet = _sheet([["Date", "h=1", "h=3", "h=12"],
                    [pd.Timestamp("1960-07-01"), 0.61, 0.74, 0.86],
                    [pd.Timestamp("1960-08-01"), 0.62, 0.74, 0.86]])  # fmt: skip
    s = academic.parse_jln_sheet(sheet, "macro")["ludvigson:macro_h1"]
    assert s.tolist() == [0.61, 0.62]
    with pytest.raises(DataError, match="h=1"):
        academic.parse_jln_sheet(sheet.drop(columns=1), "macro")


def test_ludvigson_zip_errors() -> None:
    with pytest.raises(DataError, match="not a zip"):
        academic.parse_ludvigson(b"<html>moved</html>")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("RealUncertaintyToCirculate.xlsx", b"")
    with pytest.raises(DataError, match="MacroUncertainty"):
        academic.parse_ludvigson(buf.getvalue())


GSW_HEAD = (
    '"Note: This is not an official Federal Reserve statistical release."\n\n'
    "Series,Compounding Convention,Mnemonic(s)\nParameters,N/A,BETA0 to TAU2\n\n"
)


def test_gsw_reads_parameters_and_blanks_the_nelson_siegel_placeholder() -> None:
    body = (
        "Date,BETA0,BETA1,BETA2,BETA3,SVENY01,TAU1,TAU2\n"
        "1961-06-14,3.9,-1.2,-1.9,0,2.98,0.34,-999.99\n"
        "1961-07-04,NA,NA,NA,NA,NA,NA,NA\n"
        "1990-03-01,8.5,-1.5,0.6,2.3,8.17,0.77,0.11\n"
    )
    out = academic.parse_gsw((GSW_HEAD + body).encode())
    assert sorted(out) == sorted(f"fed_gsw:feds200628:{p}" for p in academic.GSW_PARAMS)
    tau2 = out["fed_gsw:feds200628:TAU2"]
    assert np.isnan(tau2.iloc[0])  # placeholder on a Nelson-Siegel day
    assert np.isnan(tau2.iloc[1])  # holiday row
    assert tau2.iloc[2] == 0.11
    assert out["fed_gsw:feds200628:BETA0"].index[2] == pd.Timestamp("1990-03-01")
    bad = body.replace("0.77,0.11", "0.77,-999.99")  # a placeholder on a Svensson day
    with pytest.raises(DataError, match="TAU2"):
        academic.parse_gsw((GSW_HEAD + bad).encode())
    with pytest.raises(DataError, match="header"):
        academic.parse_gsw(GSW_HEAD.encode())
    with pytest.raises(DataError, match="TAU1"):
        academic.parse_gsw((GSW_HEAD + body.replace("TAU1", "TAUX")).encode())


def _kp_line(day: str, hour: float, ap: int) -> str:
    y, m, d = day.split("-")
    return f"{y} {m} {d} {hour:04.1f} {hour + 1.5:05.2f} 0.0 0.0 2.000 {ap:4d} 1"


def test_kp_daily_ap_is_the_mean_of_eight_intervals() -> None:
    lines = ["# header", "#YYY MM DD hh.h hh._m days days_m Kp ap D"]
    first = [0, 2, 4, 6, 8, 10, 12, 14]  # mean 7
    lines += [_kp_line("1932-01-01", 3.0 * h, ap) for h, ap in enumerate(first)]
    lines += [_kp_line("1932-01-02", 3.0 * h, 5 if h else -1) for h in range(8)]  # one missing
    lines += [_kp_line("1932-01-03", 3.0 * h, 7) for h in range(7)]  # only seven intervals
    s = academic.parse_kp("\n".join(lines).encode())["gfz:Ap"]
    assert s.iloc[0] == 7.0
    assert np.isnan(s.iloc[1])
    assert np.isnan(s.iloc[2])
    with pytest.raises(DataError, match="10 fields"):
        academic.parse_kp(b"1932 01 01 00.0 01.50 0.0 0.0 2.000 7\n")


def test_every_source_is_wired_and_configured() -> None:
    from second_derivative.ingest.config import SOURCES, load_datasets

    assert set(academic.SOURCES) <= set(SOURCES)
    configured = {d.source for d in load_datasets()}
    assert set(academic.SOURCES) <= configured


# --- batch 5 ----------------------------------------------------------------------------------


def test_anxious_index_is_stored_under_the_survey_quarter() -> None:
    sheet = _sheet([[None] * 4, [None] * 4, [None] * 4,
                    ["Obs Year", "Obs Quarter", "Anxious Index", "RECESS"],
                    [1968, 4, 20.0, None], [1969, 1, 25.0, None], [2027, 1, 17.4, None],
                    [2027, None, None, None]])  # fmt: skip
    s = academic.parse_anxious_sheet(sheet)["philly_fed:anxious_index"]
    # the value for 1969Q1 comes from the 1968Q4 survey
    assert s.to_dict() == {pd.Timestamp("1968-07-01"): 20.0, pd.Timestamp("1968-10-01"): 25.0,
                           pd.Timestamp("2026-10-01"): 17.4}  # fmt: skip
    bad = sheet.copy()
    bad.iloc[5, 1] = 5
    with pytest.raises(DataError, match="quarter"):
        academic.parse_anxious_sheet(bad)
    with pytest.raises(DataError, match="Obs Year"):
        academic.parse_anxious_sheet(sheet.iloc[4:])


def test_goyal_sheets_date_codes_and_columns() -> None:
    m = _sheet([["yyyymm", "price", "ndrbl"], [195801, 1.0, None], [195802, 1.0, -0.1],
                [202412, 1.0, 0.2]])  # fmt: skip
    s = academic.parse_goyal_sheet(m, "Monthly")["goyal:ndrbl"]
    assert s.to_dict() == {pd.Timestamp("1958-02-01"): -0.1, pd.Timestamp("2024-12-01"): 0.2}
    q = _sheet([["yyyyq", "cay"], [19521, 0.01], [19524, -0.02]])
    assert academic.parse_goyal_sheet(q, "Quarterly")["goyal:cay"].index.tolist() == [
        pd.Timestamp("1952-01-01"), pd.Timestamp("1952-10-01")]  # fmt: skip
    a = _sheet([["yyyy", "eqis"], [1927, 0.27]])
    eqis = academic.parse_goyal_sheet(a, "Annual")["goyal:eqis"]
    assert eqis.index[0] == pd.Timestamp("1927-01-01")
    with pytest.raises(DataError, match="bad date code"):
        academic.parse_goyal_sheet(_sheet([["yyyymm", "ndrbl"], [195813, 1.0]]), "Monthly")
    with pytest.raises(DataError, match="cay"):
        academic.parse_goyal_sheet(_sheet([["yyyyq", "CAY"], [19521, 0.01]]), "Quarterly")


def test_hwi_decimal_years_become_months() -> None:
    sheet = _sheet([["The data ...", None, None], ["year", "V_hwi", "V/LF"],
                    [1951, 2313.2, 3.73], [1951.083333, 2295.7, 3.72],
                    [1951.916667, 2000.0, 3.1], [2021.583333, 10439, 6.46]])  # fmt: skip
    s = academic.parse_hwi_sheet(sheet)["barnichon:vacancy_rate"]
    want = ("1951-01-01", "1951-02-01", "1951-12-01", "2021-08-01")
    assert s.index.tolist() == [pd.Timestamp(d) for d in want]
    assert s.iloc[-1] == 6.46
    bad = sheet.copy()
    bad.iloc[1, 2] = "V"
    with pytest.raises(DataError, match="header"):
        academic.parse_hwi_sheet(bad)


def _ritter(rows: list[list[object]]) -> pd.DataFrame:
    note = ["The columns are the month, year, average first-day % return, gross and net volume",
            "of IPOs that priced above the midpoint"]  # fmt: skip
    out = pd.DataFrame(rows, columns=range(6))
    out[6] = None
    out.iloc[0, 6], out.iloc[1, 6] = note
    return out


def test_ritter_centuries_counts_and_missing_cells() -> None:
    sheet = _ritter([
        [1, 60, 13.8, 16, "see 1975", "see 1980"],
        [2, 60, 8.0, 16, None, None],
        [12, 74, ".", 0, None, None],
        [1, 75, -1.4, 3, 1, None],
        [12, 99, 60.1, 70, 50, 80],
        [1, 0, 50.0, 40, 30, 70],
        [3, 1, 5.0, 4, ".", None],  # from 1975 a missing net count stays missing
        [11, 26, "na", None, None, None],
        ["the gross count includes SPACs", None, None, None, None, None],
    ])  # fmt: skip
    out = academic.parse_ritter_sheet(sheet)
    ret, count = out["ritter:first_day_return"], out["ritter:ipo_count"]
    assert ret.index[[0, 4, 5]].tolist() == [pd.Timestamp("1960-01-01"),
        pd.Timestamp("1999-12-01"), pd.Timestamp("2000-01-01")]  # fmt: skip
    assert np.isnan(ret.iloc[2])
    assert count.tolist()[:6] == [16, 16, 0, 1, 50, 30]  # gross before 1975, net after
    assert np.isnan(count.iloc[6])  # not the gross count of 4
    assert np.isnan(count.iloc[7])
    bad = sheet.copy()
    bad.iloc[1, 2] = "n/a"
    with pytest.raises(ValueError, match="n/a"):
        academic.parse_ritter_sheet(bad)
    swapped = sheet.copy()
    swapped.iloc[5, 1] = 98  # 1998 after 1999: out of order
    with pytest.raises(DataError, match="order"):
        academic.parse_ritter_sheet(swapped)
    moved = sheet.copy()
    moved.iloc[0, 6] = "something else"
    with pytest.raises(DataError, match="layout"):
        academic.parse_ritter_sheet(moved)


def test_sf_news_and_fci_g() -> None:
    sheet = _sheet([["date", "News Sentiment"], [pd.Timestamp("1980-01-01"), -0.04],
                    [pd.Timestamp("1980-01-02"), -0.11]])  # fmt: skip
    assert academic.parse_sf_news_sheet(sheet)["frbsf:news_sentiment"].tolist() == [-0.04, -0.11]
    csv = (b"date,FCI-G Index (one-year lookback),FFR\n1990-01-31,0.03,-0.07\n"
           b"1990-02-28,0.002,-0.08\n")  # fmt: skip
    s = academic.parse_fci_g(csv)["fed_fci:fci_g_1yr"]
    assert s.to_dict() == {pd.Timestamp("1990-01-31"): 0.03, pd.Timestamp("1990-02-28"): 0.002}
    with pytest.raises(DataError, match="layout"):
        academic.parse_fci_g(b"date,FCI-G Index (three-year lookback)\n1990-01-31,0.1\n")


# --- batch 6 ----------------------------------------------------------------------------------


def test_pink_sheet_gold_and_copper_by_month_code() -> None:
    sheet = _sheet([["World Bank", None, None, None], [None, None, None, None],
                    [None, None, None, None], ["Updated", None, None, None],
                    [None, "Crude oil", "Copper", "Gold"],
                    [None, "($/bbl)", "($/mt)", "($/troy oz)"], ["1960M01", 1.63, 715, 35.27],
                    ["1960M02", 1.63, 728, 35.27], ["2025M12", 60.0, 11000, 4309.23]])  # fmt: skip
    parsed = academic.parse_pink_sheet(sheet)
    s = parsed["worldbank:gold"]
    assert s.index.tolist() == [pd.Timestamp("1960-01-01"), pd.Timestamp("1960-02-01"),
                                pd.Timestamp("2025-12-01")]  # fmt: skip
    assert s.iloc[-1] == 4309.23
    assert parsed["worldbank:copper"].tolist() == [715.0, 728.0, 11000.0]
    for col, name in ((3, "Gold"), (2, "Copper")):
        moved = sheet.copy()
        moved.iloc[4, col] = "Silver"
        with pytest.raises(DataError, match=name):
            academic.parse_pink_sheet(moved)


def test_eia_months_dated_on_the_first() -> None:
    sheet = _sheet([["Back to Contents", "Data 1: ..."], ["Sourcekey", "MDIUPUS2"],
                    ["Date", "U.S. Product Supplied ..."],
                    [pd.Timestamp("1945-01-15"), 808],
                    [pd.Timestamp("1945-02-15"), 810]])  # fmt: skip
    s = academic.parse_eia_sheet(sheet)["eia:distillate_supplied"]
    assert s.to_dict() == {pd.Timestamp("1945-01-01"): 808.0, pd.Timestamp("1945-02-01"): 810.0}
    wrong = sheet.copy()
    wrong.iloc[1, 1] = "MGFUPUS2"
    with pytest.raises(DataError, match="MDIUPUS2"):
        academic.parse_eia_sheet(wrong)


def test_eia_crude_stocks_weekly_on_the_friday() -> None:
    sheet = _sheet([["Back to Contents", "Data 1: ..."], ["Sourcekey", "WCESTUS1"],
                    ["Date", "Weekly U.S. Ending Stocks excluding SPR ..."],
                    [pd.Timestamp("1982-08-20"), 338764],
                    [pd.Timestamp("1982-08-27"), 336138]])  # fmt: skip
    s = academic.parse_eia_crude_sheet(sheet)["eia:crude_stocks"]
    assert s.to_dict() == {pd.Timestamp("1982-08-20"): 338764.0,
                           pd.Timestamp("1982-08-27"): 336138.0}  # fmt: skip
    wrong = sheet.copy()
    wrong.iloc[1, 1] = "WCRSTUS1"  # stocks including the SPR: a different series
    with pytest.raises(DataError, match="WCESTUS1"):
        academic.parse_eia_crude_sheet(wrong)


HEATING_OIL_SERIES = "EER_EPD2F_PF4_Y35NY_DPG"  # an EIA series code, not a credential


def test_eia_spot_prices_on_the_trading_day() -> None:
    sheet = _sheet([["Back to Contents", "Data 1: ..."], ["Sourcekey", HEATING_OIL_SERIES],
                    ["Date", "New York Harbor No. 2 Heating Oil ..."],
                    [pd.Timestamp("1986-06-02"), 0.42]])  # fmt: skip
    sid = "eia:heating_oil_nyh"
    assert academic.parse_eia_spot_sheet(sheet, sid, HEATING_OIL_SERIES)[sid].to_dict() == {
        pd.Timestamp("1986-06-02"): 0.42
    }
    with pytest.raises(DataError, match="EER_EPMRU"):
        academic.parse_eia_spot_sheet(sheet, sid, "EER_EPMRU_PF4_Y35NY_DPG")


def _rigs_sheet(september_1982: float) -> pd.DataFrame:
    return _sheet([["Back to Contents", "Data 1: ..."], ["Sourcekey", "E_ERTRR0_XR0_NUS_C"],
                   ["Date", "U.S. Crude Oil and Natural Gas Rotary Rigs in Operation (Count)"],
                   [pd.Timestamp("1982-08-15"), 2620],
                   [pd.Timestamp("1982-09-15"), september_1982],
                   [pd.Timestamp("1982-10-15"), 4283]])  # fmt: skip


def test_eia_rig_counts_correct_the_one_known_misprint() -> None:
    """EIA's file prints 4,283 rigs for 1982-09; its Monthly Energy Review has 2,483. Only that
    month with that value is touched, so a correction by EIA passes through."""
    aug, sep, octo = (pd.Timestamp(f"1982-{m}-01") for m in ("08", "09", "10"))
    rigs = academic.parse_eia_rigs_sheet(_rigs_sheet(4283))["eia:rig_count"]
    assert rigs.to_dict() == {aug: 2620.0, sep: 2483.0, octo: 4283.0}
    assert academic.parse_eia_rigs_sheet(_rigs_sheet(2490))["eia:rig_count"][sep] == 2490.0
    wrong = _rigs_sheet(4283)
    wrong.iloc[1, 1] = "E_ERTRRG_XR0_NUS_C"  # gas rigs only
    with pytest.raises(DataError, match="E_ERTRR0_XR0_NUS_C"):
        academic.parse_eia_rigs_sheet(wrong)


def test_wsts_worldwide_rows_by_year_block() -> None:
    months = ["January", "February"] + [f"M{i}" for i in range(3, 13)]
    sheet = _sheet([["Blue Book", *[None] * 12], ["(c)", *[None] * 12], ["1000 US$", *[None] * 12],
                    [None, *months], [1986, *[None] * 12],
                    ["Americas", *[1.0] * 12], ["Worldwide", *[float(m) for m in range(1, 13)]],
                    [1987.0, *[None] * 12], ["Worldwide", 13.0, 14.0, *[None] * 10]])  # fmt: skip
    s = academic.parse_wsts_sheet(sheet)["wsts:billings_worldwide"]
    assert len(s) == 14
    assert s[pd.Timestamp("1986-12-01")] == 12.0
    assert s[pd.Timestamp("1987-02-01")] == 14.0
    moved = sheet.copy()
    moved.iloc[3, 1] = "Jan"
    with pytest.raises(DataError, match="month header"):
        academic.parse_wsts_sheet(moved)


def test_nahb_history_table() -> None:
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    sheet = _sheet([["Table 2. HMI", *[None] * 12], ["(SA)", *[None] * 12], [None, *months],
                    [1985, 50, 58, *[54] * 10], [2026.0, 37, 37, *[None] * 10],
                    ["Source: NAHB", *[None] * 12]])  # fmt: skip
    s = academic.parse_nahb_sheet(sheet)["nahb:hmi"]
    assert len(s) == 14
    assert s[pd.Timestamp("1985-02-01")] == 58.0
    assert s.index[-1] == pd.Timestamp("2026-02-01")
    wrong = sheet.copy()
    wrong.iloc[2, 1] = "January"
    with pytest.raises(DataError, match="month header"):
        academic.parse_nahb_sheet(wrong)


def test_noaa_mean_temperature_in_degrees() -> None:
    csv = (b'"STATION","DATE","TMAX","TMIN","PRCP"\n'
           b'"USW00094728","1869-01-01","-17","-56","0"\n'
           b'"USW00094728","1869-01-02","100",,"0"\n')  # fmt: skip
    s = academic.parse_noaa(csv)["noaa:central_park_tmean"]
    assert s.iloc[0] == pytest.approx(-3.65)  # tenths of a degree
    assert np.isnan(s.iloc[1])
    with pytest.raises(DataError, match="layout"):
        academic.parse_noaa(b'"STATION","DATE","TAVG"\n"X","1869-01-01","1"\n')


def test_ar539_states_by_reflected_week() -> None:
    lines = ['"st","rptdate","c1","c2","c3","c8"']
    for st in (*academic.DOL_STATES, "PR"):
        lines += [
            f'"{st}","1986-02-15",6,1986-02-08,100,9',
            f'"{st}","1986-02-22",7,1986-02-15,120,9',
        ]
    out = academic.parse_ar539("\n".join(lines).encode())
    assert len(out) == 51
    assert "dol:ar539:PR" not in out
    assert out["dol:ar539:NY"].to_dict() == {pd.Timestamp("1986-02-08"): 100.0,
                                             pd.Timestamp("1986-02-15"): 120.0}  # fmt: skip
    few = "\n".join(line for line in lines if not line.startswith('"WY"'))
    with pytest.raises(DataError, match="WY"):
        academic.parse_ar539(few.encode())


def test_mps_monthly_sheet() -> None:
    sheet = _sheet([["Year", "Month", "MPS", "MPS_ORTH"], [1988, 2, 0.012, -0.018],
                    [2023, 12, -0.082, -0.044]])  # fmt: skip
    s = academic.parse_mps_sheet(sheet)["frbsf:mps"]
    assert s.to_dict() == {pd.Timestamp("1988-02-01"): 0.012, pd.Timestamp("2023-12-01"): -0.082}


# --- batch 7 ----------------------------------------------------------------------------------


def _bls(rows: list[tuple[str, str, str]], status: str = "REQUEST_SUCCEEDED") -> bytes:
    data = [{"year": y, "period": p, "value": v, "footnotes": [{}]} for y, p, v in rows]
    doc = {"status": status, "message": [],
           "Results": {"series": [{"seriesID": "CES0500000022", "data": data}]}}  # fmt: skip
    return json.dumps(doc).encode()


def test_bls_windows_merge_and_annual_averages_are_dropped() -> None:
    a = _bls([("1991", "M02", "38.6"), ("1991", "M01", "35.8"), ("1991", "M13", "40.0")])
    b = _bls([("2001", "M01", "50.5")])
    s = academic.parse_bls(a, b)["bls:payroll_diffusion_3m"]
    assert s.to_dict() == {pd.Timestamp("1991-01-01"): 35.8, pd.Timestamp("1991-02-01"): 38.6,
                           pd.Timestamp("2001-01-01"): 50.5}  # fmt: skip
    with pytest.raises(DataError, match="twice"):
        academic.parse_bls(a, a)
    with pytest.raises(DataError, match="request failed"):
        academic.parse_bls(_bls([], status="REQUEST_NOT_PROCESSED"))
    with pytest.raises(DataError, match="no data"):
        academic.parse_bls(_bls([]))


class _FakeBls:
    """Answers BLS POSTs: data for windows starting before 2021, empty after."""

    def __init__(self) -> None:
        self.starts: list[str] = []

    def post(self, url: str, json: dict[str, object], timeout: int) -> object:
        start = str(json["startyear"])
        self.starts.append(start)
        rows = [(start, "M01", "50.0")] if int(start) < 2021 else []
        body = _bls(rows)
        return type("R", (), {"status_code": 200, "content": body, "text": ""})()


def test_bls_download_stops_at_the_first_empty_window() -> None:
    fake = _FakeBls()
    got = academic.fetch_bls(fake)  # type: ignore[arg-type]
    assert fake.starts == ["1991", "2001", "2011", "2021"]
    assert [d.name for d in got] == ["ces_diffusion_1991.json", "ces_diffusion_2001.json",
                                     "ces_diffusion_2011.json"]  # fmt: skip


def _cli_csv(countries: tuple[str, ...], measure: str = "LI") -> bytes:
    head = "STRUCTURE,REF_AREA,FREQ,MEASURE,ADJUSTMENT,METHODOLOGY,TIME_PERIOD,OBS_VALUE"
    rows = [head]
    for c in countries:
        rows += [f"DATAFLOW,{c},M,{measure},AA,H,1962-02,99.5",
                 f"DATAFLOW,{c},M,{measure},AA,H,1962-01,100.1"]  # fmt: skip
    return "\n".join(rows).encode()


def test_oecd_cli_one_series_per_country_aggregates_ignored() -> None:
    out = academic.parse_oecd_cli(_cli_csv((*academic.OECD_CLI_COUNTRIES, "G7")))
    assert len(out) == len(academic.OECD_CLI_COUNTRIES)
    assert "oecd:cli:G7" not in out
    assert out["oecd:cli:USA"].to_dict() == {pd.Timestamp("1962-01-01"): 100.1,
                                             pd.Timestamp("1962-02-01"): 99.5}  # fmt: skip
    with pytest.raises(DataError, match="USA"):
        academic.parse_oecd_cli(_cli_csv(tuple(c for c in academic.OECD_CLI_COUNTRIES
                                               if c != "USA")))  # fmt: skip
    with pytest.raises(DataError, match="unexpected series"):
        academic.parse_oecd_cli(_cli_csv(academic.OECD_CLI_COUNTRIES, measure="BCICP"))


# Table 9 as pypdf extracts it from the real file (checked 2026-11-23), shortened: the summary
# page, then the year-by-year page with the stray "2,051" the PDF puts inside the 2013 row
_T9_SUMMARY = ("Table 9 Fraction of IPOs with Negative Earnings\nYear \nNumber  \nof IPOs \n"
               "Percentage \nTech Stocks \nPercentage of  \nIPOs with EPS<0 \n"
               "1980-1989 2,047 1 29% 19%   9.2%   6.8% \n")  # fmt: skip
_T9_HEAD = ("Year \nNumber  \nof IPOs \n Percentage \nTech Stocks \nPercentage of  \n"
            "IPOs with EPS<0 \nMean First-day Returns \n")  # fmt: skip


def _t9_years(first: int, last: int) -> str:
    rows = []
    for y in range(first, last + 1):
        if y == 2013:
            rows.append("2013 158 \n2,051 \n 29% 63% 20.2% 21.9% ")
        else:
            rows.append(f"{y} 1,071  31% {y % 50 + 10}%   7.1% 16.5% ")
    return "\n".join(rows) + "\n  1980-2025       9,343  36% 43% 26.7% 13.3% "


def test_ritter_table_9_year_rows() -> None:
    pages = ["contents: Table 9: Fraction of IPOs with Negative Earnings", _T9_SUMMARY,
             _T9_HEAD + _t9_years(1980, 2025)]  # fmt: skip
    s = academic.parse_ritter_eps_pages(pages)["ritter:negative_eps_share"]
    assert s.index[0] == pd.Timestamp("1980-01-01")
    assert s.index[-1] == pd.Timestamp("2025-01-01")
    assert s[pd.Timestamp("1980-01-01")] == pytest.approx(0.40)  # 1980 % 50 + 10 = 40%
    assert s[pd.Timestamp("2013-01-01")] == pytest.approx(0.63)  # not the 29% tech share
    with pytest.raises(DataError, match="consecutive"):
        academic.parse_ritter_eps_pages([_T9_HEAD + _t9_years(1981, 2025)])
    with pytest.raises(DataError, match="found 0"):
        academic.parse_ritter_eps_pages([_T9_SUMMARY])
    swapped = _T9_HEAD.replace("Tech Stocks", "X").replace("Mean First", "Tech Stocks")
    with pytest.raises(DataError, match="new order"):
        academic.parse_ritter_eps_pages([swapped + _t9_years(1980, 2025)])


def test_goyal_kmz_panel_renames_the_predictors() -> None:
    cols: list[object] = ["yyyymm", "price", *academic.KMZ_COLUMNS]
    sheet = _sheet([cols, [192601, 1.0, *range(len(academic.KMZ_COLUMNS))],
                    [192602, 1.0, *[np.nan] * len(academic.KMZ_COLUMNS)]])  # fmt: skip
    out = academic.parse_goyal_kmz(sheet)
    assert sorted(out) == sorted(f"goyal:kmz:{n}" for n in academic.KMZ_COLUMNS.values())
    assert out["goyal:kmz:dp"].to_dict() == {pd.Timestamp("1926-01-01"): 10.0}  # d/p, column 10
    with pytest.raises(DataError, match="b/m"):
        academic.parse_goyal_kmz(sheet.drop(columns=cols.index("b/m")))
