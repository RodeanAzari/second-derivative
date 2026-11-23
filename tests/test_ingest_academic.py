"""Parsers for the research-file sources (wave 1, batch 4): layouts as the real files have them
(checked 2026-11-23), and loud failures when a layout changes."""

import io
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
