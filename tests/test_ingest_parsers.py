"""Parsers against small synthetic files in each source's real layout (no network, §15.3)."""

import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from second_derivative.errors import DataError
from second_derivative.ingest import files, fred

# --- Cboe -------------------------------------------------------------------------------------

VIX_CSV = b"""DATE,OPEN,HIGH,LOW,CLOSE
01/02/1990,17.240000,17.240000,17.240000,17.240000
01/03/1990,18.190000,18.190000,18.190000,18.190000
11/13/2026,18.780000,20.920000,17.640000,19.300000
"""
VVIX_CSV = b"""DATE,VVIX
03/06/2006,71.730000
03/07/2006,70.000000
"""


def test_cboe_reads_close_column_and_month_first_dates() -> None:
    out = files.parse_cboe(VIX_CSV, "VIX")["cboe:VIX"]
    assert out.index[-1] == pd.Timestamp("2026-11-13")  # 11/13 is month/day
    assert out.iloc[-1] == pytest.approx(19.30)  # CLOSE, not HIGH or OPEN
    assert len(out) == 3


def test_cboe_reads_single_value_files() -> None:
    out = files.parse_cboe(VVIX_CSV, "VVIX")["cboe:VVIX"]
    assert out.tolist() == pytest.approx([71.73, 70.0])


def test_cboe_layout_change_fails_loudly() -> None:
    with pytest.raises(DataError, match="close column"):
        files.parse_cboe(b"DATE,OPEN\n01/02/1990,1\n", "VIX")
    with pytest.raises(DataError, match="DATE"):
        files.parse_cboe(b"WHEN,CLOSE\n01/02/1990,1\n", "VIX")


# --- Fed EBP ----------------------------------------------------------------------------------

EBP_CSV = b"""date,gz_spread,ebp,est_prob
1973-01-01,1.13,-0.0476,0.18
1973-02-01,1.07,-0.0570,0.17
"""


def test_ebp_gives_three_monthly_series() -> None:
    out = files.parse_ebp(EBP_CSV)
    assert set(out) == {"fed_ebp:ebp", "fed_ebp:gz_spread", "fed_ebp:est_prob"}
    assert out["fed_ebp:ebp"].loc["1973-02-01"] == pytest.approx(-0.0570)


def test_ebp_column_change_fails_loudly() -> None:
    with pytest.raises(DataError, match="columns"):
        files.parse_ebp(b"date,ebp\n1973-01-01,1\n")


# --- Yahoo (yfinance CSV) -----------------------------------------------------------------------

YAHOO_CSV = b"""Date,Adj Close,Close,High,Low,Open,Volume
1927-12-30,17.66,17.66,17.66,17.66,17.66,0
1928-01-03,17.76,17.76,17.80,17.70,0.0,0
1950-01-03,16.66,16.66,16.66,16.66,16.66,1260000
"""


def test_yahoo_gives_ohlc_and_volume_and_drops_non_positive_values() -> None:
    out = files.parse_yahoo(YAHOO_CSV, "^GSPC")
    fields = ("open", "high", "low", "close", "volume")
    assert set(out) == {f"yahoo:^GSPC:{f}" for f in fields}
    vol = out["yahoo:^GSPC:volume"]
    assert vol.isna().sum() == 2  # 0 before 1950 means unknown
    assert vol.loc["1950-01-03"] == 1_260_000
    assert out["yahoo:^GSPC:high"].loc["1928-01-03"] == pytest.approx(17.80)
    assert np.isnan(out["yahoo:^GSPC:open"].loc["1928-01-03"])  # 0.0 is not a price


# Traded: 120 on day 1, a 2-for-1 split on day 2 (61), 62 with a 0.45 dividend and a 0.15
# capital gains distribution on day 3, a 3-for-1 split on day 4 (21). Yahoo divides every
# earlier price and payment by the later ratios. Columns in yfinance's order, Capital Gains
# included (funds), as a real download gives them.
YAHOO_ACTIONS_CSV = b"""\
Date,Adj Close,Capital Gains,Close,Dividends,High,Low,Open,Stock Splits,Volume
2026-12-01,20.0,0.0,20.0,0.0,20.0,20.0,20.0,0.0,100
2026-12-02,20.333333,0.0,20.333333,0.0,20.333333,20.333333,20.333333,2.0,100
2026-12-03,20.666667,0.05,20.666667,0.15,20.666667,20.666667,20.666667,0.0,100
2026-12-04,21.0,0.0,21.0,0.0,21.0,21.0,21.0,3.0,100
"""


def test_yahoo_actions_give_prices_and_dividends_as_traded_and_the_split_ratios() -> None:
    out = files.parse_yahoo(YAHOO_ACTIONS_CSV, "SPLQ")
    close = out["yahoo:SPLQ:close_unadjusted"]
    assert close.tolist() == pytest.approx([120.0, 61.0, 62.0, 21.0], rel=1e-6)
    assert out["yahoo:SPLQ:dividend"].dropna().to_dict() == {
        pd.Timestamp("2026-12-03"): pytest.approx(0.6)
    }
    assert out["yahoo:SPLQ:split"].dropna().to_dict() == {
        pd.Timestamp("2026-12-02"): 2.0,
        pd.Timestamp("2026-12-04"): 3.0,
    }
    assert out["yahoo:SPLQ:close"].tolist() == pytest.approx([20.0, 20.333333, 20.666667, 21.0])
    assert "yahoo:^GSPC:dividend" not in files.parse_yahoo(YAHOO_CSV, "^GSPC")


def test_yahoo_missing_column_fails_loudly() -> None:
    with pytest.raises(DataError, match="columns missing"):
        files.parse_yahoo(b"Date,Close\n2020-01-02,1\n", "^GSPC")


# --- Shiller ----------------------------------------------------------------------------------


def shiller_sheet(header_overrides: dict[int, str] | None = None) -> pd.DataFrame:
    """The ie_data.xls "Data" sheet layout: 7 title rows, the header row, data, a footnote."""
    width = 22
    header: list[object] = [None] * width
    header[:7] = ["Date", "P", "D", "E", "CPI", "Fraction", "Rate GS10"]
    header[12] = "CAPE"
    for col, text in (header_overrides or {}).items():
        header[col] = text
    rows: list[list[object]] = [[None] * width for _ in range(7)]
    rows[1][0] = 'Stock Market Data Used in "Irrational Exuberance"'
    rows.append(header)

    def data(code: float, p: float, d: float | None, cape: float | None) -> list[object]:
        row: list[object] = [None] * width
        row[:7] = [code, p, d, d, 12.0, code + 0.04, 5.32]
        row[12] = cape
        return row

    rows.append(data(1871.01, 4.44, 0.26, None))
    rows.append(data(1871.1, 4.50, 0.26, None))  # October, written as .1
    rows.append(data(1881.11, 6.19, 0.30, 18.5))
    rows.append(data(2026.12, 7700.0, None, 40.7))
    footnote: list[object] = [None] * width
    footnote[1] = "Oct price is Oct 2nd close"
    rows.append(footnote)
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    ("code", "month"), [(1871.01, 1), (1871.1, 10), (1881.11, 11), (2026.12, 12), (2026.09, 9)]
)
def test_shiller_date_codes(code: float, month: int) -> None:
    assert files.shiller_period(code) == pd.Timestamp(year=int(code), month=month, day=1)


def test_shiller_bad_date_code_fails() -> None:
    with pytest.raises(DataError, match="date code"):
        files.shiller_period(2026.13)


def test_shiller_sheet_parses_columns_and_drops_footnotes() -> None:
    out = files.parse_shiller_sheet(shiller_sheet())
    assert set(out) == {f"shiller:{n}" for n in files.SHILLER_COLUMNS}
    price = out["shiller:price"]
    assert list(price.index) == [
        pd.Timestamp("1871-01-01"),
        pd.Timestamp("1871-10-01"),
        pd.Timestamp("1881-11-01"),
        pd.Timestamp("2026-12-01"),
    ]
    assert price.loc["1871-10-01"] == pytest.approx(4.50)
    assert out["shiller:gs10"].iloc[0] == pytest.approx(5.32)
    cape = out["shiller:cape"]
    assert cape.isna().sum() == 2  # blank cells stay missing (dropped at stamping)
    assert cape.loc["2026-12-01"] == pytest.approx(40.7)


def test_shiller_layout_change_fails_loudly() -> None:
    with pytest.raises(DataError, match="CAPE"):
        files.parse_shiller_sheet(shiller_sheet({12: "TR CAPE"}))


# --- Ken French ---------------------------------------------------------------------------------

FRENCH_INDUSTRIES = """ This file was created by CMPT_IND_RETS using the 202509 CRSP database.
 It contains value- and equal-weighted returns for 49 industry portfolios.
 Missing data are indicated by -99.99 or -999.

  Average Value Weighted Returns -- Daily
         ,Agric ,Food  ,Soda
19260701,   0.56,  -0.07, -99.99
19260702,   1.00,   0.20,  -999
19260706,  -0.10,   0.30,   0.40

  Average Equal Weighted Returns -- Daily
         ,Agric ,Food  ,Soda
19260701,   9.99,   9.99,   9.99
"""

FRENCH_FACTORS = """This file was created by CMPT_ME_BEME_RETS_DAILY using the 202509 CRSP database.
The Tbill return is the simple daily rate.

,Mkt-RF,SMB,HML,RF
19260701,    0.09,   -0.25,   -0.27,    0.01
19260702,    0.45,   -0.33,   -0.06,    0.01

Copyright 2025 Kenneth R. French
"""


def test_french_takes_the_value_weighted_table_only() -> None:
    out = files.parse_french_csv(FRENCH_INDUSTRIES, "49_Industry_Portfolios_daily")
    agric = out["french:49_Industry_Portfolios_daily:Agric"]
    assert agric.tolist() == pytest.approx([0.56, 1.00, -0.10])  # 9.99 is equal-weighted


def test_french_missing_codes_become_missing() -> None:
    out = files.parse_french_csv(FRENCH_INDUSTRIES, "49_Industry_Portfolios_daily")
    soda = out["french:49_Industry_Portfolios_daily:Soda"]
    assert soda.isna().tolist() == [True, True, False]


def test_french_factor_file_and_zip() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("F-F_Research_Data_Factors_daily.CSV", FRENCH_FACTORS)
    out = files.parse_french(buffer.getvalue(), "F-F_Research_Data_Factors_daily")
    assert set(out) == {
        f"french:F-F_Research_Data_Factors_daily:{c}" for c in ("Mkt-RF", "SMB", "HML", "RF")
    }
    assert out["french:F-F_Research_Data_Factors_daily:RF"].index[-1] == pd.Timestamp("1926-07-02")


def test_french_rejects_an_equal_weighted_first_table() -> None:
    text = FRENCH_INDUSTRIES.replace("Value Weighted", "Equal Weighted", 1)
    with pytest.raises(DataError, match="value-weighted"):
        files.parse_french_csv(text, "49_Industry_Portfolios_daily")


def test_french_annual_be_me_table_dated_january_first() -> None:
    text = (
        "  Average Value Weighted Returns -- Annual\n,Agric,Food\n  1926,  10.0,  20.0\n\n"
        "  Sum of BE / Sum of ME\n,Agric,Food \n  1926,   0.77, -99.99\n  1927,   0.63,   0.59\n"
        "\n  Value-Weighted Average of BE/ME\n,Agric,Food\n  1926,   9.0,   9.0\n"
    )
    out = files.parse_french_csv(text, "49_Industry_Portfolios_be_me")
    agric = out["french:49_Industry_Portfolios_be_me:Agric"]
    assert agric.to_dict() == {pd.Timestamp("1926-01-01"): 0.77, pd.Timestamp("1927-01-01"): 0.63}
    food = out["french:49_Industry_Portfolios_be_me:Food"]
    assert food.isna().tolist() == [True, False]  # -99.99 is missing, not a ratio


def test_french_ragged_row_and_bad_zip_fail_loudly() -> None:
    ragged = FRENCH_FACTORS.replace("19260702,    0.45,", "19260702,")
    with pytest.raises(DataError, match="fields"):
        files.parse_french_csv(ragged, "F-F_Research_Data_Factors_daily")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("a.csv", "x")
        archive.writestr("b.csv", "y")
    with pytest.raises(DataError, match="one CSV"):
        files.parse_french(buffer.getvalue(), "x")
    with pytest.raises(DataError, match="no daily table"):
        files.parse_french_csv("nothing here\n", "x")


# --- FRED / ALFRED JSON -------------------------------------------------------------------------


def fred_page(rows: list[tuple[str, str, str]], count: int, offset: int = 0) -> bytes:
    return json.dumps(
        {
            "count": count,
            "offset": offset,
            "observations": [
                {"realtime_start": rt, "realtime_end": "9999-12-31", "date": d, "value": v}
                for d, rt, v in rows
            ],
        }
    ).encode()


def test_fred_parse_reads_vintages_and_dots() -> None:
    page = fred_page(
        [("2000-01-01", "2000-02-16", "168.7"), ("2000-01-01", "2000-03-01", ".")], count=2
    )
    out = fred.parse([page])
    assert out["realtime_start"].tolist() == [
        pd.Timestamp("2000-02-16"),
        pd.Timestamp("2000-03-01"),
    ]
    assert out["value"].iloc[0] == pytest.approx(168.7)
    assert np.isnan(out["value"].iloc[1])


def test_fred_parse_errors() -> None:
    with pytest.raises(DataError, match="Bad Request"):
        fred.parse([json.dumps({"error_code": 400, "error_message": "Bad Request."}).encode()])
    with pytest.raises(DataError, match="no observations"):
        fred.parse([fred_page([], count=0)])


FRENCH_MONTHLY = """ This file was created using the 202609 CRSP database.
 It contains value- and equal-weighted returns for 49 industry portfolios.

  Average Value Weighted Returns -- Monthly
       ,Agric,Food ,Soda
192607,   2.37,   0.12, -99.99

  Number of Firms in Portfolios
       ,Agric,Food ,Soda
192607,      5,     29,    0
192608,      5,     30,  -99.99

  Average Firm Size
       ,Agric,Food ,Soda
192607,   9.99,   9.99,   9.99
"""


def test_french_firm_counts_table_monthly() -> None:
    out = files.parse_french_csv(FRENCH_MONTHLY, "49_Industry_Portfolios")
    assert set(out) == {f"french:49_Industry_Portfolios:{c}" for c in ("Agric", "Food", "Soda")}
    food = out["french:49_Industry_Portfolios:Food"]
    assert food.tolist() == [29.0, 30.0]  # the firm counts, not the returns or the sizes
    assert list(food.index) == [pd.Timestamp("1926-07-01"), pd.Timestamp("1926-08-01")]
    assert out["french:49_Industry_Portfolios:Soda"].isna().tolist() == [False, True]


def test_french_average_firm_size_is_its_own_dataset() -> None:
    out = files.parse_french_csv(FRENCH_MONTHLY, "49_Industry_Portfolios_avg_size")
    assert set(out) == {
        f"french:49_Industry_Portfolios_avg_size:{c}" for c in ("Agric", "Food", "Soda")
    }
    assert out["french:49_Industry_Portfolios_avg_size:Food"].tolist() == [9.99]


def test_french_avg_size_downloads_the_industry_file() -> None:
    class Session:
        url = ""

        def get(self, url: str, **_: object) -> object:
            Session.url = url
            raise DataError("stop")

    with pytest.raises(DataError):
        files.fetch_french(Session(), "49_Industry_Portfolios_avg_size")  # type: ignore[arg-type]
    assert Session.url.endswith("/49_Industry_Portfolios_CSV.zip")


def test_french_named_table_missing_is_an_error() -> None:
    with pytest.raises(DataError, match="not found"):
        files.parse_french_csv(FRENCH_INDUSTRIES, "49_Industry_Portfolios")


# --- Margin debt: FINRA workbook, archived NYSE table, splice ---------------------------------

_FINRA_HEADER = [
    "Year-Month",
    files.FINRA_DEBIT,
    "Free Credit Balances in Customers' Cash Accounts",
]


def _finra_sheet(rows: list[list[object]]) -> pd.DataFrame:
    return pd.DataFrame([_FINRA_HEADER, *rows])


def test_finra_sheet_newest_first_becomes_month_starts() -> None:
    s = files.parse_finra_sheet(_finra_sheet([["2026-10", 1448360, 1], ["2026-09", 1480054, 2]]))
    assert list(s.index) == [pd.Timestamp("2026-09-01"), pd.Timestamp("2026-10-01")]
    assert list(s) == [1480054.0, 1448360.0]


@pytest.mark.parametrize(
    "sheet",
    [
        pd.DataFrame([["Month", files.FINRA_DEBIT], ["2026-10", 1]]),
        pd.DataFrame([["Year-Month", "Debit"], ["2026-10", 1]]),
        _finra_sheet([["Oct 2026", 1, 1]]),
        _finra_sheet([["2026-10", 1, 1], ["2026-10", 2, 2]]),
        _finra_sheet([["2026-10", "n/a", 1]]),
    ],
)
def test_finra_layout_changes_fail_loudly(sheet: pd.DataFrame) -> None:
    with pytest.raises((DataError, ValueError)):
        files.parse_finra_sheet(sheet)


def _nyse_page(*years: tuple[int, str, list[str]]) -> bytes:
    parts = ["<html><body><p>Facts and Figures &gt; Margin Debt</p>"]
    for year, intro, months in years:
        cells = "".join(f"<tr><td>{m}</td><td>${v}</td><td>$1,000</td></tr>" for m, v in
                        (x.split("=") for x in months))  # fmt: skip
        parts.append(
            f"<p>Securities market credit ($ in mils.), {year}</p><p>{intro}</p>"
            f"<table><tr><td>End of month</td><td>Margin debt</td><td>Credit balances</td></tr>"
            f"{cells}</table>"
        )
    parts.append("<p>FRB Initial margin requirements</p></body></html>")
    return "".join(parts).encode()


def test_nyse_table_reads_every_year_including_ones_with_an_intro() -> None:
    page = _nyse_page(
        (1964, "", ["January=5,000", "February=5,100"]),
        (1963, "The total amounts of customers&#39; net debit balances...",
         ["December=4,900", "January=4,236"]),
    )  # fmt: skip
    s = files.parse_nyse_margin(page)
    assert s.to_dict() == {
        pd.Timestamp("1963-01-01"): 4236.0, pd.Timestamp("1963-12-01"): 4900.0,
        pd.Timestamp("1964-01-01"): 5000.0, pd.Timestamp("1964-02-01"): 5100.0,
    }  # fmt: skip


def test_nyse_table_errors() -> None:
    with pytest.raises(DataError, match="not found"):
        files.parse_nyse_margin(b"<html>nothing here</html>")
    twice = _nyse_page((1990, "", ["May=1"]), (1990, "", ["May=2"]))
    with pytest.raises(DataError, match="twice"):
        files.parse_nyse_margin(twice)
    wrong = _nyse_page((1990, "", ["May=1"])).replace(b"Margin debt", b"Free credit")
    with pytest.raises(DataError, match="margin debt"):
        files.parse_nyse_margin(wrong)


def _monthly(start: str, values: list[float]) -> pd.Series:
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="MS"))


def test_splice_keeps_nyse_and_chains_finra_growth_from_its_last_month() -> None:
    nyse = _monthly("2017-01-01", [100.0, 110.0, 120.0])  # ends 2017-03
    finra = _monthly("2017-01-01", [200.0, 210.0, 240.0, 264.0, 288.0])
    out = files.splice_margin(nyse, finra)
    pd.testing.assert_series_equal(out[:"2017-03-01"], nyse, check_names=False, check_freq=False)
    # scale 120/240 = 0.5: FINRA growth survives the join exactly
    assert out["2017-04-01"] == pytest.approx(132.0)
    assert out["2017-05-01"] == pytest.approx(144.0)
    assert out["2017-04-01"] / out["2017-03-01"] == pytest.approx(264 / 240)


def test_splice_needs_a_finra_value_in_the_last_nyse_month() -> None:
    with pytest.raises(DataError, match="join"):
        files.splice_margin(_monthly("2017-01-01", [1.0, 2.0]), _monthly("2018-01-01", [3.0]))
