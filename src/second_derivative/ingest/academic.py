"""Download and parse the research-file sources of wave 1, batch 4 (spec/08 §8.4).

Iacoviello (geopolitical risk, trade policy uncertainty), policyuncertainty.com (equity market
volatility tracker, monetary policy uncertainty), the Philadelphia Fed (partisan conflict),
Ludvigson (macro and financial uncertainty), the Fed's Gurkaynak-Sack-Wright yield curve and
GFZ Potsdam (the geomagnetic Ap index). Each `parse_*` is a pure function from the file (or its
sheet, read without a header) to `{series_id: values by period date}`; a changed layout fails
loudly instead of being guessed at.
"""

import io
import json
import re
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pypdf
import requests

from second_derivative.errors import DataError
from second_derivative.ingest.http import get_bytes, post_json
from second_derivative.ingest.raw import Download

Parsed = dict[str, pd.Series]

GPR_URL = "https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls"
TPU_URL = "https://www.matteoiacoviello.com/tpu_files/tpu_web_latest.xlsx"
EMV_URL = "https://www.policyuncertainty.com/media/EMV_Data.xlsx"
MPU_URL = "https://www.policyuncertainty.com/media/US_MPU_Monthly.xlsx"
PCI_URL = (
    "https://www.philadelphiafed.org/-/media/frbp/assets/data-visualizations/partisan-conflict.xlsx"
)
ANXIOUS_URL = (
    "https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/"
    "survey-of-professional-forecasters/anxious-index/anxious_index_chart.xlsx"
)
# Goyal-Welch-Zafirov "all data up to 2025" and Barnichon's help-wanted index are Google
# Sheets uploads; their ids change only if the authors re-upload (then this fails loudly).
GOYAL_URL = (
    "https://docs.google.com/spreadsheets/d/17mw_IpaiLFDrGnrPRQ2o1ugV5nJsZuD1/export?format=xlsx"
)
HWI_URL = (
    "https://docs.google.com/spreadsheets/d/1fkMinSHkjTL99-bLZYFldQ8rHtgh8lxd/export?format=xlsx"
)
RITTER_URL = "https://site.warrington.ufl.edu/ritter/files/IPOALL.xlsx"
RITTER_STATS_URL = "https://site.warrington.ufl.edu/ritter/files/IPO-Statistics.pdf"
BLS_URL = "https://api.bls.gov/publicAPI/v1/timeseries/data/"
OECD_CLI_URL = (
    "https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_STES@DF_CLI,4.1/.M.LI...AA...H"
)
SF_NEWS_URL = "https://www.frbsf.org/wp-content/uploads/news_sentiment_data.xlsx"
FCI_G_URL = "https://www.federalreserve.gov/econres/notes/feds-notes/fci_g_public_monthly_1yr.csv"
SF_MPS_URL = "https://www.frbsf.org/wp-content/uploads/monetary-policy-surprises-data.xlsx"
WB_PAGE = "https://www.worldbank.org/en/research/commodity-markets"
EIA_DISTILLATE_URL = "https://www.eia.gov/dnav/pet/hist_xls/MDIUPUS2m.xls"
EIA_CRUDE_URL = "https://www.eia.gov/dnav/pet/hist_xls/WCESTUS1w.xls"
# Daily New York Harbor spot prices ($/gallon), 1986-06 on, for the 3-2-1 crack spread.
EIA_GASOLINE_URL = "https://www.eia.gov/dnav/pet/hist_xls/EER_EPMRU_PF4_Y35NY_DPGd.xls"
EIA_HEATING_OIL_URL = "https://www.eia.gov/dnav/pet/hist_xls/EER_EPD2F_PF4_Y35NY_DPGd.xls"
# Rotary rigs in operation (Baker Hughes), monthly from 1973. Not the same table's csv.php page
# nor api.eia.gov: both answer HTTP 403 since 2026-12-18 (spec/decisions.md 2026-12-23).
EIA_RIGS_URL = "https://www.eia.gov/dnav/ng/hist_xls/E_ERTRR0_XR0_NUS_Cm.xls"
# (month, value in the file, right value). The Monthly Energy Review gives 2,483, and the months
# on either side are 2,620 and 2,402.
EIA_RIGS_MISPRINT = (pd.Timestamp("1982-09-01"), 4283.0, 2483.0)
WSTS_PAGE = "https://www.wsts.org/67/Historical-Billings-Report"
_WSTS_HREF = re.compile(r'href="([^"]*WSTS-Historical-Billings-Report[^"]*\.xlsx)"')
NAHB_PAGE = "https://www.nahb.org/news-and-economics/housing-economics/indices/housing-market-index"
_NAHB_HREF = re.compile(r'href="([^"]*t2-national-hmi-history[^"]*\.xls[^"]*)"')
NOAA_CP_URL = (
    "https://www.ncei.noaa.gov/data/global-historical-climatology-network-daily/access/"
    "USW00094728.csv"
)
DOL_AR539_URL = "https://oui.doleta.gov/unemploy/csv/ar539.csv"
_WB_HREF = re.compile(
    r'href="(https://thedocs\.worldbank\.org/[^"]*CMO-Historical-Data-Monthly\.xlsx)"'
)
JLN_PAGE = "https://www.sydneyludvigson.com/macro-and-financial-uncertainty-indexes"
GSW_URL = "https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv"
KP_URL = "https://kp.gfz-potsdam.de/app/files/Kp_ap_since_1932.txt"

_JLN_HREF = re.compile(r'href="([^"]*/s/MacroFinanceUncertainty_[^"/]+\.zip)"')
_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August",
           "September", "October", "November", "December")  # fmt: skip
GSW_PARAMS = ("BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2")


def _series(dates: list[pd.Timestamp] | pd.DatetimeIndex, values: object, sid: str) -> pd.Series:
    out = pd.Series(
        pd.to_numeric(pd.Series(values), errors="raise").astype("float64").to_numpy(),
        index=pd.DatetimeIndex(dates).astype("datetime64[us]"),
        name=sid,
    )
    if out.index.has_duplicates:
        raise DataError(f"{sid}: the file gives some dates twice")
    return out.sort_index()


def _header(sheet: pd.DataFrame, need: Sequence[str], sid: str) -> list[str]:
    header = [str(v).strip() for v in sheet.iloc[0]]
    missing = [n for n in need if n not in header]
    if missing:
        raise DataError(f"{sid}: layout changed: columns {missing} not in header {header}")
    return header


def _year_month_rows(sheet: pd.DataFrame, sid: str) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Return the body rows that carry a numeric Year and Month (a trailing source note does
    not), dated the month's first day. A row with only one of the two is an error."""
    body = sheet.iloc[1:]
    year = pd.to_numeric(body.iloc[:, 0], errors="coerce")
    month = pd.to_numeric(body.iloc[:, 1], errors="coerce")
    if (year.isna() != month.isna()).any():
        raise DataError(f"{sid}: a row has a year without a month or the reverse")
    keep = year.notna().to_numpy()
    dates = pd.to_datetime(
        {"year": year[keep].astype(int), "month": month[keep].astype(int), "day": 1}
    )
    return body[keep], pd.DatetimeIndex(dates)


def _dated_column(sheet: pd.DataFrame, date_col: str, value_col: str, sid: str) -> pd.Series:
    """Return `value_col` against `date_col` (dates as Excel dates or ISO text); rows without
    a date (notes) are dropped."""
    header = _header(sheet, [date_col, value_col], sid)
    body = sheet.iloc[1:]
    dates = pd.to_datetime(body.iloc[:, header.index(date_col)], errors="coerce")
    keep = dates.notna().to_numpy()
    return _series(pd.DatetimeIndex(dates[keep]), body.iloc[:, header.index(value_col)][keep], sid)


def _read_sheet(content: bytes, sheet: str | int = 0) -> pd.DataFrame:
    return pd.read_excel(io.BytesIO(content), sheet_name=sheet, header=None, engine="calamine")


# --- Iacoviello: geopolitical risk (GPR) and trade policy uncertainty (TPU) ------------------


def parse_gpr_sheet(sheet: pd.DataFrame) -> Parsed:
    """Return `iacoviello:GPRH`, the historical GPR index from 1900 (monthly, dated the 1st)."""
    return {"iacoviello:GPRH": _dated_column(sheet, "month", "GPRH", "iacoviello:GPRH")}


def parse_tpu_sheet(sheet: pd.DataFrame) -> Parsed:
    """Return `iacoviello:TPU`, the monthly newspaper TPU index from 1960 (`TPU_MONTHLY`)."""
    return {"iacoviello:TPU": _dated_column(sheet, "DATE", "TPU", "iacoviello:TPU")}


def fetch_iacoviello(session: requests.Session) -> list[Download]:
    """Download the GPR and TPU files."""
    return [
        Download("iacoviello", "data_gpr_export.xls", GPR_URL, get_bytes(session, GPR_URL)),
        Download("iacoviello", "tpu_web_latest.xlsx", TPU_URL, get_bytes(session, TPU_URL)),
    ]


def parse_iacoviello(gpr: bytes, tpu: bytes) -> Parsed:
    """Parse both Iacoviello files."""
    return {**parse_gpr_sheet(_read_sheet(gpr)), **parse_tpu_sheet(_read_sheet(tpu, "TPU_MONTHLY"))}


# --- policyuncertainty.com: EMV tracker and monetary policy uncertainty ----------------------

EMV_COLUMN = "Overall EMV Tracker"
MPU_COLUMN = "BBD MPU Index Based on 10 Major Papers"


def _year_month_column(sheet: pd.DataFrame, column: str, sid: str) -> pd.Series:
    header = _header(sheet, ["Year", "Month", column], sid)
    if header[:2] != ["Year", "Month"]:
        raise DataError(f"{sid}: layout changed: first columns are {header[:2]}")
    body, dates = _year_month_rows(sheet, sid)
    return _series(dates, body.iloc[:, header.index(column)].to_numpy(), sid)


def parse_emv_sheet(sheet: pd.DataFrame) -> Parsed:
    """Return `epu:EMV`, the overall equity market volatility tracker (monthly, from 1985)."""
    return {"epu:EMV": _year_month_column(sheet, EMV_COLUMN, "epu:EMV")}


def parse_mpu_sheet(sheet: pd.DataFrame) -> Parsed:
    """Return `epu:MPU`, Baker-Bloom-Davis monetary policy uncertainty on 10 major papers."""
    return {"epu:MPU": _year_month_column(sheet, MPU_COLUMN, "epu:MPU")}


def fetch_epu(session: requests.Session) -> list[Download]:
    """Download the EMV and MPU files."""
    return [
        Download("epu", "EMV_Data.xlsx", EMV_URL, get_bytes(session, EMV_URL)),
        Download("epu", "US_MPU_Monthly.xlsx", MPU_URL, get_bytes(session, MPU_URL)),
    ]


def parse_epu(emv: bytes, mpu: bytes) -> Parsed:
    """Parse both policyuncertainty.com files."""
    return {**parse_emv_sheet(_read_sheet(emv)), **parse_mpu_sheet(_read_sheet(mpu))}


# --- Philadelphia Fed: partisan conflict --------------------------------------------------------


def parse_pci_sheet(sheet: pd.DataFrame) -> Parsed:
    """Return `philly_fed:partisan_conflict` (Azzimonti's index; month names, dated the 1st)."""
    sid = "philly_fed:partisan_conflict"
    header = _header(sheet, ["Year", "Month", "Partisan Conflict"], sid)
    body = sheet.iloc[1:]
    body = body[body.notna().any(axis=1)]
    names = body.iloc[:, header.index("Month")].astype(str).str.strip()
    bad = sorted(set(names) - set(_MONTHS))
    if bad:
        raise DataError(f"{sid}: unknown month names {bad}")
    years = pd.to_numeric(body.iloc[:, header.index("Year")], errors="raise").astype(int)
    dates = [
        pd.Timestamp(year=y, month=_MONTHS.index(m) + 1, day=1)
        for y, m in zip(years, names, strict=True)
    ]
    return {sid: _series(dates, body.iloc[:, header.index("Partisan Conflict")].to_numpy(), sid)}


def parse_anxious_sheet(sheet: pd.DataFrame) -> Parsed:
    """Return `philly_fed:anxious_index`: the Survey of Professional Forecasters' mean
    probability (percent) that real GDP falls in the quarter after the survey. The file dates
    each value by that target quarter; it is stored under the survey quarter (one earlier,
    dated its first day), whose survey is published in its second month."""
    sid = "philly_fed:anxious_index"
    first = [str(v).strip() for v in sheet.iloc[:, 0]]
    if "Obs Year" not in first:
        raise DataError(f"{sid}: layout changed: no 'Obs Year' header row")
    top = first.index("Obs Year")
    header = [str(v).strip() for v in sheet.iloc[top]]
    if header[:3] != ["Obs Year", "Obs Quarter", "Anxious Index"]:
        raise DataError(f"{sid}: layout changed: header {header}")
    body = sheet.iloc[top + 1 :, :3]
    body = body[pd.to_numeric(body.iloc[:, 2], errors="coerce").notna()]
    year = pd.to_numeric(body.iloc[:, 0], errors="raise").astype(int)
    quarter = pd.to_numeric(body.iloc[:, 1], errors="raise").astype(int)
    if not quarter.between(1, 4).all():
        raise DataError(f"{sid}: a quarter outside 1-4")
    index = year.to_numpy() * 4 + quarter.to_numpy() - 1 - 1  # survey quarter, 0-based
    survey = pd.to_datetime({"year": index // 4, "month": (index % 4) * 3 + 1, "day": 1})
    return {sid: _series(pd.DatetimeIndex(survey), body.iloc[:, 2].to_numpy(), sid)}


def fetch_philly_fed(session: requests.Session) -> list[Download]:
    """Download the partisan conflict and anxious index files."""
    return [
        Download("philly_fed", "partisan-conflict.xlsx", PCI_URL, get_bytes(session, PCI_URL)),
        Download("philly_fed", "anxious_index_chart.xlsx", ANXIOUS_URL,
                 get_bytes(session, ANXIOUS_URL)),
    ]  # fmt: skip


def parse_philly_fed(pci: bytes, anxious: bytes) -> Parsed:
    """Parse the partisan conflict and anxious index files."""
    return {
        **parse_pci_sheet(_read_sheet(pci)),
        **parse_anxious_sheet(_read_sheet(anxious, "Data")),
    }


# --- Ludvigson: macro and financial uncertainty (JLN, LMN) ------------------------------------

JLN_FILES = {"macro": "MacroUncertaintyToCirculate.xlsx",
             "financial": "FinancialUncertaintyToCirculate.xlsx"}  # fmt: skip


def parse_jln_sheet(sheet: pd.DataFrame, kind: str) -> Parsed:
    """Return `ludvigson:<kind>_h1`, the one-month-ahead uncertainty (monthly, dated the 1st)."""
    sid = f"ludvigson:{kind}_h1"
    return {sid: _dated_column(sheet, "Date", "h=1", sid)}


def fetch_ludvigson(session: requests.Session) -> list[Download]:
    """Find the current uncertainty zip on Ludvigson's page (its name changes with each
    update) and download it."""
    page = get_bytes(session, JLN_PAGE).decode("utf-8", errors="replace")
    match = _JLN_HREF.search(page)
    if match is None:
        raise DataError(f"ludvigson: no MacroFinanceUncertainty zip link on {JLN_PAGE}")
    url = match.group(1)
    if url.startswith("/"):
        url = "https://www.sydneyludvigson.com" + url
    return [Download("ludvigson", "MacroFinanceUncertainty.zip", url, get_bytes(session, url))]


def parse_ludvigson(content: bytes) -> Parsed:
    """Parse the macro and financial files inside the zip."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(content))
    except zipfile.BadZipFile as exc:
        raise DataError(f"ludvigson: not a zip file: {exc}") from exc
    out: Parsed = {}
    for kind, name in JLN_FILES.items():
        if name not in archive.namelist():
            raise DataError(f"ludvigson: {name} not in the zip ({archive.namelist()})")
        out.update(parse_jln_sheet(_read_sheet(archive.read(name)), kind))
    return out


# --- Fed: Gurkaynak, Sack & Wright yield curve parameters ---------------------------------------


def parse_gsw(content: bytes) -> Parsed:
    """Return the daily Svensson parameters as `fed_gsw:feds200628:<param>` (BETA0-3 in
    percent, TAU1-2 in years). Before 1980 the curve is Nelson-Siegel: BETA3 is 0 and TAU2
    missing. The file has a preamble; the table starts at the line beginning "Date,"."""
    text = content.decode("utf-8", errors="replace")
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("Date,")]
    if len(starts) != 1:
        raise DataError("fed_gsw: layout changed: expected one header line starting 'Date,'")
    frame = pd.read_csv(io.StringIO("\n".join(lines[starts[0] :])), na_values=["NA"])
    missing = [p for p in GSW_PARAMS if p not in frame.columns]
    if missing:
        raise DataError(f"fed_gsw: columns {missing} missing")
    dates = pd.DatetimeIndex(pd.to_datetime(frame["Date"], format="%Y-%m-%d"))
    # Nelson-Siegel days give TAU2 as a -999.99 placeholder; it means "no second hump"
    nelson_siegel = frame["BETA3"] == 0
    bad = frame["TAU2"].notna() & (frame["TAU2"] <= 0) & ~nelson_siegel
    if bad.any():
        raise DataError(
            f"fed_gsw: TAU2 not positive on Svensson days, e.g. {frame['Date'][bad].iloc[0]}"
        )
    frame["TAU2"] = frame["TAU2"].where(~nelson_siegel)
    out: Parsed = {}
    for p in GSW_PARAMS:
        sid = f"fed_gsw:feds200628:{p}"
        out[sid] = _series(dates, frame[p].to_numpy(), sid)
    return out


def fetch_fed_gsw(session: requests.Session) -> list[Download]:
    """Download the GSW parameter file."""
    return [Download("fed_gsw", "feds200628.csv", GSW_URL, get_bytes(session, GSW_URL))]


# --- GFZ Potsdam: geomagnetic Ap ----------------------------------------------------------------


def parse_kp(content: bytes) -> Parsed:
    """Return `gfz:Ap`, the daily planetary amplitude: the mean of the day's eight three-hour
    ap values (UT days). A day with a missing interval (-1) or fewer than eight is missing."""
    rows = [
        line.split()
        for line in content.decode("ascii", errors="replace").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    if not rows or any(len(r) != 10 for r in rows):
        raise DataError("gfz: layout changed: expected 10 fields per data line")
    table = np.array(rows, dtype=object)
    days = pd.to_datetime(
        pd.Series(table[:, 0]) + "-" + pd.Series(table[:, 1]) + "-" + pd.Series(table[:, 2]),
        format="%Y-%m-%d",
    )
    ap = pd.Series(table[:, 8].astype("float64"), index=days)
    ap = ap.where(ap >= 0)
    grouped = ap.groupby(level=0)
    daily = grouped.mean().where((grouped.count() == 8) & (grouped.size() == 8))
    return {"gfz:Ap": _series(pd.DatetimeIndex(daily.index), daily.to_numpy(), "gfz:Ap")}


def fetch_gfz(session: requests.Session) -> list[Download]:
    """Download the Kp/ap file since 1932."""
    return [Download("gfz", "Kp_ap_since_1932.txt", KP_URL, get_bytes(session, KP_URL))]


# --- Goyal-Welch-Zafirov predictor data ---------------------------------------------------------

GOYAL_SERIES = {"Monthly": ("ndrbl",), "Quarterly": ("cay",), "Annual": ("eqis",)}


def _goyal_dates(codes: pd.Series, sheet: str) -> pd.DatetimeIndex:
    c = pd.to_numeric(codes, errors="raise").astype(int)
    if sheet == "Monthly":
        year, month = c // 100, c % 100
    elif sheet == "Quarterly":
        year, month = c // 10, (c % 10 - 1) * 3 + 1
    else:
        year, month = c, pd.Series(1, index=c.index)
    if not month.between(1, 12).all():
        raise DataError(f"goyal: a bad date code in the {sheet} sheet")
    return pd.DatetimeIndex(pd.to_datetime({"year": year, "month": month, "day": 1}))


def parse_goyal_sheet(sheet: pd.DataFrame, name: str) -> Parsed:
    """Return `goyal:<column>` for the columns used from one sheet (Monthly: yyyymm,
    Quarterly: yyyyq, Annual: yyyy), each dated the period's first day; missing values
    dropped."""
    first = {"Monthly": "yyyymm", "Quarterly": "yyyyq", "Annual": "yyyy"}[name]
    columns = GOYAL_SERIES[name]
    header = _header(sheet, [first, *columns], f"goyal:{name}")
    if header[0] != first:
        raise DataError(f"goyal: {name} sheet does not start with {first}")
    body = sheet.iloc[1:]
    dates = _goyal_dates(body.iloc[:, 0], name)
    out: Parsed = {}
    for col in columns:
        sid = f"goyal:{col}"
        out[sid] = _series(dates, body.iloc[:, header.index(col)].to_numpy(), sid).dropna()
    return out


# Kelly-Malamud-Zhou (2024) predictors: the Welch-Goyal monthly set (i/k, quarterly, left out)
# plus the market return and the bill rate, stored as the panel `goyal:kmz:<name>`.
KMZ_COLUMNS = {"ret": "ret", "Rfree": "rfree", "dfy": "dfy", "infl": "infl", "svar": "svar",
               "d/e": "de", "lty": "lty", "tms": "tms", "tbl": "tbl", "dfr": "dfr", "d/p": "dp",
               "d/y": "dy", "ltr": "ltr", "e/p": "ep", "b/m": "bm", "ntis": "ntis"}  # fmt: skip


def parse_goyal_kmz(sheet: pd.DataFrame) -> Parsed:
    """Return `goyal:kmz:<name>` for the KMZ predictors from the Monthly sheet (dated the
    month's first day; missing values dropped)."""
    header = _header(sheet, ["yyyymm", *KMZ_COLUMNS], "goyal:kmz")
    body = sheet.iloc[1:]
    dates = _goyal_dates(body.iloc[:, 0], "Monthly")
    out: Parsed = {}
    for col, name in KMZ_COLUMNS.items():
        sid = f"goyal:kmz:{name}"
        out[sid] = _series(dates, body.iloc[:, header.index(col)].to_numpy(), sid).dropna()
    return out


def fetch_goyal(session: requests.Session) -> list[Download]:
    """Download the predictor workbook."""
    return [Download("goyal", "goyal_welch_zafirov_2025.xlsx", GOYAL_URL,
                     get_bytes(session, GOYAL_URL))]  # fmt: skip


def parse_goyal(content: bytes) -> Parsed:
    """Parse the Monthly, Quarterly and Annual sheets."""
    out: Parsed = {}
    for name in GOYAL_SERIES:
        out.update(parse_goyal_sheet(_read_sheet(content, name), name))
    out.update(parse_goyal_kmz(_read_sheet(content, "Monthly")))
    return out


# --- Barnichon composite help-wanted index ------------------------------------------------------


def parse_hwi_sheet(sheet: pd.DataFrame) -> Parsed:
    """Return `barnichon:vacancy_rate`, the composite help-wanted index in vacancies per 100
    people in the labour force (V/LF), monthly from 1951 (decimal-year dates)."""
    sid = "barnichon:vacancy_rate"
    first = [str(v).strip() for v in sheet.iloc[:, 0]]
    if "year" not in first:
        raise DataError(f"{sid}: layout changed: no 'year' header row")
    top = first.index("year")
    header = [str(v).strip() for v in sheet.iloc[top]]
    if header[:3] != ["year", "V_hwi", "V/LF"]:
        raise DataError(f"{sid}: layout changed: header {header}")
    body = sheet.iloc[top + 1 :, :3]
    body = body[pd.to_numeric(body.iloc[:, 0], errors="coerce").notna()]
    decimal = pd.to_numeric(body.iloc[:, 0], errors="raise").to_numpy(dtype="float64")
    year = np.floor(decimal + 1e-6).astype(int)
    month = np.rint((decimal - year) * 12).astype(int) + 1
    if not ((month >= 1) & (month <= 12)).all():
        raise DataError(f"{sid}: a date is not a whole month")
    dates = pd.DatetimeIndex(pd.to_datetime({"year": year, "month": month, "day": 1}))
    return {sid: _series(dates, body.iloc[:, 2].to_numpy(), sid)}


def fetch_barnichon(session: requests.Session) -> list[Download]:
    """Download the help-wanted index workbook."""
    return [Download("barnichon", "composite_hwi.xlsx", HWI_URL, get_bytes(session, HWI_URL))]


def parse_barnichon(content: bytes) -> Parsed:
    """Parse the workbook's first sheet."""
    return parse_hwi_sheet(_read_sheet(content))


# --- Ritter: IPO first-day returns ---------------------------------------------------------------


def parse_ritter_sheet(sheet: pd.DataFrame) -> Parsed:
    """Return `ritter:first_day_return` (average first-day return, percent; missing in months
    without IPOs) and `ritter:ipo_count` (the net count of operating-company IPOs, or before
    1975, when the file has no net count, the gross count), monthly from 1960. Rows are month
    (1-12) and two-digit year in order; the century is 1900 from 60, else 2000. Cells "." and
    "na" are missing, as are the "see 1975"-style notes; any other text is an error."""
    note = " ".join(str(v) for v in sheet.iloc[:2, 6])
    if "average first-day % return" not in note or "net volume" not in note:
        raise DataError("ritter: layout changed: column note no longer describes the columns")
    month = pd.to_numeric(sheet.iloc[:, 0], errors="coerce")
    yy = pd.to_numeric(sheet.iloc[:, 1], errors="coerce")
    rows = sheet[month.between(1, 12) & yy.notna()]
    m = month[rows.index].astype(int)
    y = yy[rows.index].astype(int)
    year = np.where(y >= 60, 1900 + y, 2000 + y)
    dates = pd.DatetimeIndex(pd.to_datetime({"year": year, "month": m, "day": 1}))
    if not dates.is_monotonic_increasing:
        raise DataError("ritter: months are not in order (two-digit years misread?)")
    ret, gross, net = (_ritter_numbers(rows.iloc[:, c]) for c in (2, 3, 4))
    count = net.where(net.notna() | (dates.year >= 1975), gross)
    return {
        "ritter:first_day_return": _series(dates, ret.to_numpy(), "ritter:first_day_return"),
        "ritter:ipo_count": _series(dates, count.to_numpy(), "ritter:ipo_count"),
    }


def _ritter_numbers(column: pd.Series) -> pd.Series:
    text = column.astype(str).str.strip()
    missing = column.isna() | text.isin([".", "na"]) | text.str.fullmatch(r"see \d{4}")
    return pd.to_numeric(column.where(~missing), errors="raise").reset_index(drop=True)


# a year row of Table 9: year, IPO count, (a stray count the PDF sometimes inserts), % tech, % EPS<0
_RITTER_EPS_ROW = re.compile(r"(?m)^\s*((?:19|20)\d\d)\s+[\d,]+\s+(?:[\d,]+\s+)?\d+%\s+(\d+)%")


def parse_ritter_eps_pages(pages: Sequence[str]) -> Parsed:
    """Return `ritter:negative_eps_share`, the fraction (0-1) of the year's IPOs with negative
    trailing earnings (Table 9 of Ritter's IPO statistics, year by year from 1980), dated
    January 1 of the year. `pages` is the text of each PDF page; exactly one page must hold
    the year-by-year table, with consecutive years."""
    found = []
    for text in pages:
        if "IPOs with EPS<0" not in text or "Tech Stocks" not in text:
            continue
        if text.index("Tech Stocks") > text.index("IPOs with EPS<0"):
            raise DataError("ritter: layout changed: Table 9 columns are in a new order")
        rows = _RITTER_EPS_ROW.findall(text)
        if len(rows) >= 20:
            found.append(rows)
    if len(found) != 1:
        raise DataError(f"ritter: expected one year-by-year Table 9 page, found {len(found)}")
    years = [int(y) for y, _ in found[0]]
    if years[0] != 1980 or years != list(range(1980, 1980 + len(years))):
        raise DataError(f"ritter: Table 9 years are not consecutive from 1980: {years}")
    values = [int(v) / 100 for _, v in found[0]]
    dates = [pd.Timestamp(year=y, month=1, day=1) for y in years]
    return {"ritter:negative_eps_share": _series(dates, values, "ritter:negative_eps_share")}


def fetch_ritter(session: requests.Session) -> list[Download]:
    """Download IPOALL.xlsx and the IPO statistics PDF."""
    return [Download("ritter", "IPOALL.xlsx", RITTER_URL, get_bytes(session, RITTER_URL)),
            Download("ritter", "IPO-Statistics.pdf", RITTER_STATS_URL,
                     get_bytes(session, RITTER_STATS_URL))]  # fmt: skip


def parse_ritter(content: bytes, stats_pdf: bytes) -> Parsed:
    """Parse the workbook's first sheet and Table 9 of the statistics PDF."""
    pages = [p.extract_text() for p in pypdf.PdfReader(io.BytesIO(stats_pdf)).pages]
    return {**parse_ritter_sheet(_read_sheet(content)), **parse_ritter_eps_pages(pages)}


# --- San Francisco Fed daily news sentiment -------------------------------------------------------


def parse_sf_news_sheet(sheet: pd.DataFrame) -> Parsed:
    """Return `frbsf:news_sentiment`, daily from 1980 (already a trailing weighted average)."""
    sid = "frbsf:news_sentiment"
    return {sid: _dated_column(sheet, "date", "News Sentiment", sid)}


MPS_SHEET = "Monthly (update 2023)"


def parse_mps_sheet(sheet: pd.DataFrame) -> Parsed:
    """Return `frbsf:mps`, Bauer and Swanson's monetary policy surprise summed over each
    month's FOMC announcements (percentage points; positive = hawkish), from 1988-02."""
    return {"frbsf:mps": _year_month_column(sheet, "MPS", "frbsf:mps")}


def fetch_frbsf(session: requests.Session) -> list[Download]:
    """Download the news sentiment and monetary policy surprise workbooks."""
    return [
        Download("frbsf", "news_sentiment_data.xlsx", SF_NEWS_URL, get_bytes(session, SF_NEWS_URL)),
        Download("frbsf", "monetary-policy-surprises-data.xlsx", SF_MPS_URL,
                 get_bytes(session, SF_MPS_URL)),
    ]  # fmt: skip


def parse_frbsf(news: bytes, mps: bytes) -> Parsed:
    """Parse the news sentiment "Data" sheet and the monthly surprise sheet."""
    return {**parse_sf_news_sheet(_read_sheet(news, "Data")),
            **parse_mps_sheet(_read_sheet(mps, MPS_SHEET))}  # fmt: skip


# --- Federal Reserve FCI-G ------------------------------------------------------------------------

FCI_G_COLUMN = "FCI-G Index (one-year lookback)"


def parse_fci_g(content: bytes) -> Parsed:
    """Return `fed_fci:fci_g_1yr`, the FCI-G with a one-year lookback, monthly from 1990
    (dated the month's last business day, as in the file)."""
    frame = pd.read_csv(io.BytesIO(content))
    if "date" not in frame.columns or FCI_G_COLUMN not in frame.columns:
        raise DataError(f"fed_fci: layout changed: columns {list(frame.columns)}")
    dates = pd.DatetimeIndex(pd.to_datetime(frame["date"], format="%Y-%m-%d"))
    return {
        "fed_fci:fci_g_1yr": _series(dates, frame[FCI_G_COLUMN].to_numpy(), "fed_fci:fci_g_1yr")
    }


def fetch_fed_fci(session: requests.Session) -> list[Download]:
    """Download the monthly one-year-lookback FCI-G file."""
    return [Download("fed_fci", "fci_g_public_monthly_1yr.csv", FCI_G_URL,
                     get_bytes(session, FCI_G_URL))]  # fmt: skip


# --- World Bank Pink Sheet: gold and copper ----------------------------------------------------

# Store name -> the Pink Sheet column: gold in $/troy oz, copper in $/mt (monthly averages, 1960-).
PINK_SHEET_COLUMNS = {"worldbank:gold": "Gold", "worldbank:copper": "Copper"}


def parse_pink_sheet(sheet: pd.DataFrame) -> Parsed:
    """Return `worldbank:gold` and `worldbank:copper` (monthly averages from 1960) from
    "Monthly Prices": commodity names on row 5, dates as 1960M01 in the first column."""
    names = [str(v).strip() for v in sheet.iloc[4]]
    codes = sheet.iloc[:, 0].astype(str).str.strip()
    rows = codes.str.fullmatch(r"\d{4}M\d{2}").to_numpy()
    dates = pd.DatetimeIndex(pd.to_datetime(codes[rows], format="%YM%m"))
    out: Parsed = {}
    for sid, column in PINK_SHEET_COLUMNS.items():
        if column not in names:
            raise DataError(f"{sid}: layout changed: no {column!r} column on row 5")
        values = pd.to_numeric(sheet.iloc[:, names.index(column)][rows], errors="coerce")
        out[sid] = _series(dates, values.to_numpy(), sid)
    return out


def fetch_worldbank(session: requests.Session) -> list[Download]:
    """Find the current Pink Sheet link (its address changes each year) and download it."""
    page = get_bytes(session, WB_PAGE).decode("utf-8", errors="replace")
    match = _WB_HREF.search(page)
    if match is None:
        raise DataError(f"worldbank: no CMO-Historical-Data-Monthly.xlsx link on {WB_PAGE}")
    url = match.group(1)
    return [Download("worldbank", "CMO-Historical-Data-Monthly.xlsx", url, get_bytes(session, url))]


def parse_worldbank(content: bytes) -> Parsed:
    """Parse the "Monthly Prices" sheet."""
    return parse_pink_sheet(_read_sheet(content, "Monthly Prices"))


# --- EIA: distillate fuel product supplied, crude oil stocks -------------------------------------


def _eia_body(sheet: pd.DataFrame, sid: str, sourcekey: str) -> pd.DataFrame:
    """Return the date and value columns below the "Date" header of an EIA history sheet,
    after checking its Sourcekey."""
    first = [str(v).strip() for v in sheet.iloc[:, 0]]
    if "Sourcekey" not in first or sheet.iloc[first.index("Sourcekey"), 1] != sourcekey:
        raise DataError(f"{sid}: layout changed: Sourcekey {sourcekey} not found")
    if "Date" not in first:
        raise DataError(f"{sid}: layout changed: no 'Date' header row")
    return sheet.iloc[first.index("Date") + 1 :, :2]


def parse_eia_sheet(sheet: pd.DataFrame) -> Parsed:
    """Return `eia:distillate_supplied` (thousand barrels a day, monthly from 1945), dated the
    month's first day (the file dates months on the 15th)."""
    sid = "eia:distillate_supplied"
    body = _eia_body(sheet, sid, "MDIUPUS2")
    dates = pd.DatetimeIndex(pd.to_datetime(body.iloc[:, 0])).to_period("M").to_timestamp()
    return {sid: _series(dates, body.iloc[:, 1].to_numpy(), sid)}


def parse_eia_crude_sheet(sheet: pd.DataFrame) -> Parsed:
    """Return `eia:crude_stocks` (thousand barrels, weekly from 1982-08), US crude oil stocks
    excluding the Strategic Petroleum Reserve, dated the Friday that ends the week."""
    sid = "eia:crude_stocks"
    body = _eia_body(sheet, sid, "WCESTUS1")
    dates = pd.DatetimeIndex(pd.to_datetime(body.iloc[:, 0]))
    return {sid: _series(dates, body.iloc[:, 1].to_numpy(), sid)}


def parse_eia_spot_sheet(sheet: pd.DataFrame, sid: str, sourcekey: str) -> Parsed:
    """Return a daily EIA spot price series ($/gallon), dated the trading day."""
    body = _eia_body(sheet, sid, sourcekey)
    dates = pd.DatetimeIndex(pd.to_datetime(body.iloc[:, 0]))
    return {sid: _series(dates, body.iloc[:, 1].to_numpy(), sid)}


def parse_eia_rigs_sheet(sheet: pd.DataFrame) -> Parsed:
    """Return `eia:rig_count`, US crude oil and natural gas rotary rigs in operation (Baker
    Hughes, monthly average, from 1973), dated the month's first day (the file dates months on
    the 15th). The misprint `EIA_RIGS_MISPRINT` is corrected; if EIA corrects it, the file's
    value is used."""
    sid = "eia:rig_count"
    body = _eia_body(sheet, sid, "E_ERTRR0_XR0_NUS_C")
    dates = pd.DatetimeIndex(pd.to_datetime(body.iloc[:, 0])).to_period("M").to_timestamp()
    rigs = _series(dates, body.iloc[:, 1].to_numpy(), sid)
    month, wrong, right = EIA_RIGS_MISPRINT
    return {sid: rigs.mask((rigs.index == month) & (rigs == wrong), right)}


def fetch_eia(session: requests.Session) -> list[Download]:
    """Download the EIA files: distillate supplied, crude stocks, the two New York Harbor spot
    prices and the rig counts."""
    files = (
        ("MDIUPUS2m.xls", EIA_DISTILLATE_URL),
        ("WCESTUS1w.xls", EIA_CRUDE_URL),
        ("EER_EPMRU_PF4_Y35NY_DPGd.xls", EIA_GASOLINE_URL),
        ("EER_EPD2F_PF4_Y35NY_DPGd.xls", EIA_HEATING_OIL_URL),
        ("E_ERTRR0_XR0_NUS_Cm.xls", EIA_RIGS_URL),
    )
    return [Download("eia", name, url, get_bytes(session, url)) for name, url in files]


def parse_eia(
    distillate: bytes, crude: bytes, gasoline: bytes, heating_oil: bytes, rigs: bytes
) -> Parsed:
    """Parse every EIA file."""
    return {
        **parse_eia_sheet(_read_sheet(distillate, "Data 1")),
        **parse_eia_crude_sheet(_read_sheet(crude, "Data 1")),
        **parse_eia_spot_sheet(
            _read_sheet(gasoline, "Data 1"), "eia:gasoline_nyh", "EER_EPMRU_PF4_Y35NY_DPG"
        ),
        **parse_eia_spot_sheet(
            _read_sheet(heating_oil, "Data 1"), "eia:heating_oil_nyh", "EER_EPD2F_PF4_Y35NY_DPG"
        ),
        **parse_eia_rigs_sheet(_read_sheet(rigs, "Data 1")),
    }


# --- WSTS: worldwide semiconductor billings --------------------------------------------------


def parse_wsts_sheet(sheet: pd.DataFrame) -> Parsed:
    """Return `wsts:billings_worldwide` (thousand US$, monthly from 1986, not seasonally
    adjusted) from the "Monthly Data" sheet: a year row (e.g. 1986) followed by region rows,
    months January to December in columns 1-12."""
    sid = "wsts:billings_worldwide"
    if [str(v).strip() for v in sheet.iloc[3, 1:3]] != ["January", "February"]:
        raise DataError(f"{sid}: layout changed: no month header on row 4")
    labels = [str(v).strip().removesuffix(".0") for v in sheet.iloc[:, 0]]
    dates: list[pd.Timestamp] = []
    values: list[float] = []
    year: int | None = None
    for i, label in enumerate(labels):
        if re.fullmatch(r"\d{4}", label):
            year = int(label)
        elif label == "Worldwide" and year is not None:
            row = pd.to_numeric(sheet.iloc[i, 1:13], errors="coerce").to_numpy(dtype="float64")
            for month, v in enumerate(row, start=1):
                if not np.isnan(v):
                    dates.append(pd.Timestamp(year=year, month=month, day=1))
                    values.append(float(v))
    if not dates:
        raise DataError(f"{sid}: no Worldwide rows found")
    return {sid: _series(pd.DatetimeIndex(dates), np.asarray(values), sid)}


def fetch_wsts(session: requests.Session) -> list[Download]:
    """Find the current Historical Billings Report link (it changes monthly) and download it."""
    page = get_bytes(session, WSTS_PAGE).decode("utf-8", errors="replace")
    match = _WSTS_HREF.search(page)
    if match is None:
        raise DataError(f"wsts: no Historical Billings Report link on {WSTS_PAGE}")
    url = match.group(1)
    return [Download("wsts", "WSTS-Historical-Billings-Report.xlsx", url, get_bytes(session, url))]


def parse_wsts(content: bytes) -> Parsed:
    """Parse the "Monthly Data" sheet."""
    return parse_wsts_sheet(_read_sheet(content, "Monthly Data"))


# --- NAHB/Wells Fargo housing market index -------------------------------------------------------


def parse_nahb_sheet(sheet: pd.DataFrame) -> Parsed:
    """Return `nahb:hmi`, the national housing market index (seasonally adjusted, monthly from
    1985), from table 2: a year in the first column, January to December in columns 1-12."""
    sid = "nahb:hmi"
    header = [str(v).strip() for v in sheet.iloc[2, 1:13]]
    if header[:2] != ["Jan", "Feb"] or len(header) != 12:
        raise DataError(f"{sid}: layout changed: no month header on row 3")
    dates: list[pd.Timestamp] = []
    values: list[float] = []
    for i in range(3, len(sheet)):
        label = str(sheet.iloc[i, 0]).strip().removesuffix(".0")
        if not re.fullmatch(r"\d{4}", label):
            continue
        row = pd.to_numeric(sheet.iloc[i, 1:13], errors="coerce").to_numpy(dtype="float64")
        for month, v in enumerate(row, start=1):
            if not np.isnan(v):
                dates.append(pd.Timestamp(year=int(label), month=month, day=1))
                values.append(float(v))
    if not dates:
        raise DataError(f"{sid}: no year rows found")
    return {sid: _series(pd.DatetimeIndex(dates), np.asarray(values), sid)}


def fetch_nahb(session: requests.Session) -> list[Download]:
    """Find this month's national HMI history file on NAHB's page and download it."""
    page = get_bytes(session, NAHB_PAGE).decode("utf-8", errors="replace")
    match = _NAHB_HREF.search(page)
    if match is None:
        raise DataError(f"nahb: no national HMI history link on {NAHB_PAGE}")
    url = "https://www.nahb.org" + match.group(1).replace("&amp;", "&")
    return [Download("nahb", "t2-national-hmi-history.xls", url, get_bytes(session, url))]


def parse_nahb(content: bytes) -> Parsed:
    """Parse the first sheet of table 2."""
    return parse_nahb_sheet(_read_sheet(content))


# --- NOAA: New York Central Park daily temperature ------------------------------------------------


def parse_noaa(content: bytes) -> Parsed:
    """Return `noaa:central_park_tmean`, the daily mean of the maximum and minimum temperature
    (degrees C) at Central Park (GHCN-Daily USW00094728; the file gives tenths of a degree).
    A day missing either is missing."""
    frame = pd.read_csv(io.BytesIO(content), usecols=lambda c: c in {"DATE", "TMAX", "TMIN"},
                        dtype={"DATE": str}, low_memory=False)  # fmt: skip
    if set(frame.columns) != {"DATE", "TMAX", "TMIN"}:
        raise DataError(f"noaa: layout changed: columns {list(frame.columns)}")
    dates = pd.DatetimeIndex(pd.to_datetime(frame["DATE"], format="%Y-%m-%d"))
    mean = (pd.to_numeric(frame["TMAX"]) + pd.to_numeric(frame["TMIN"])) / 20.0
    return {"noaa:central_park_tmean": _series(dates, mean.to_numpy(), "noaa:central_park_tmean")}


def fetch_noaa(session: requests.Session) -> list[Download]:
    """Download the Central Park station file."""
    return [Download("noaa", "USW00094728.csv", NOAA_CP_URL, get_bytes(session, NOAA_CP_URL))]


# --- Department of Labor: weekly initial claims by state (ETA 539) -------------------------------

DOL_STATES = (
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID", "IL", "IN", "IA",
    "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM",
    "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA",
    "WV", "WI", "WY",
)  # fmt: skip


def parse_ar539(content: bytes) -> Parsed:
    """Return `dol:ar539:<state>`, weekly state UI initial claims (column c3) by the week they
    reflect (c2, a Saturday), for the 50 states and DC (Puerto Rico and the Virgin Islands
    left out). Summed over states they match the national not-seasonally-adjusted count to
    within a few percent."""
    frame = pd.read_csv(io.BytesIO(content), usecols=["st", "c2", "c3"], dtype={"st": str})
    missing = sorted(set(DOL_STATES) - set(frame["st"]))
    if missing:
        raise DataError(f"dol: states missing from ar539: {missing}")
    out: Parsed = {}
    for st, part in frame[frame["st"].isin(DOL_STATES)].groupby("st"):
        sid = f"dol:ar539:{st}"
        dates = pd.DatetimeIndex(pd.to_datetime(part["c2"], format="%Y-%m-%d"))
        out[sid] = _series(dates, part["c3"].to_numpy(), sid)
    return out


def fetch_dol(session: requests.Session) -> list[Download]:
    """Download the ETA 539 file."""
    return [Download("dol", "ar539.csv", DOL_AR539_URL, get_bytes(session, DOL_AR539_URL))]


# --- BLS: private payroll diffusion index -------------------------------------------------------

BLS_SERIES = {"CES0500000022": "payroll_diffusion_3m"}  # total private, 3-month span, SA
BLS_FIRST_YEAR = 1991
_BLS_LAST_YEAR = 2200  # a guard: the download loop stops at the first empty window


def parse_bls(*contents: bytes) -> Parsed:
    """Return `bls:<name>` for each series in `BLS_SERIES` (monthly, dated the 1st) from
    BLS API v1 responses covering consecutive year windows."""
    values: dict[str, dict[pd.Timestamp, float]] = {sid: {} for sid in BLS_SERIES}
    for content in contents:
        doc = json.loads(content)
        if doc.get("status") != "REQUEST_SUCCEEDED":
            raise DataError(f"bls: request failed: {doc.get('message')}")
        for series in doc["Results"]["series"]:
            if series["seriesID"] not in BLS_SERIES:
                raise DataError(f"bls: unexpected series {series['seriesID']}")
            for row in series["data"]:
                if not re.fullmatch(r"M(0[1-9]|1[0-2])", row["period"]):
                    continue  # M13 is an annual average
                day = pd.Timestamp(year=int(row["year"]), month=int(row["period"][1:]), day=1)
                if day in values[series["seriesID"]]:
                    raise DataError(f"bls: {series['seriesID']} {day:%Y-%m} appears twice")
                values[series["seriesID"]][day] = float(row["value"])
    out: Parsed = {}
    for code, name in BLS_SERIES.items():
        if not values[code]:
            raise DataError(f"bls: no data for {code}")
        sid = f"bls:{name}"
        got = pd.Series(values[code]).sort_index()
        out[sid] = _series(pd.DatetimeIndex(got.index), got.to_numpy(), sid)
    return out


def _bls_window_has_data(content: bytes) -> bool:
    doc = json.loads(content)
    return any(s["data"] for s in doc.get("Results", {}).get("series", []))


def fetch_bls(session: requests.Session) -> list[Download]:
    """Download the series in ten-year windows (the v1 API limit, no key needed) from 1991
    until a window comes back empty."""
    out: list[Download] = []
    for start in range(BLS_FIRST_YEAR, _BLS_LAST_YEAR, 10):
        payload = {"seriesid": list(BLS_SERIES), "startyear": str(start),
                   "endyear": str(start + 9)}  # fmt: skip
        content = post_json(session, BLS_URL, payload)
        if not _bls_window_has_data(content):
            break
        out.append(Download("bls", f"ces_diffusion_{start}.json", BLS_URL, content))
    if not out:
        raise DataError("bls: no data returned")
    return out


# --- OECD composite leading indicators ------------------------------------------------------------

# the countries with an OECD CLI (aggregates such as G7 and NAFTA left out); a country that
# disappears from the file is an error, a new one is ignored until it is added here
OECD_CLI_COUNTRIES = ("AUS", "BRA", "CAN", "CHN", "DEU", "ESP", "FRA", "GBR", "IDN", "IND",
                      "ITA", "JPN", "KOR", "MEX", "TUR", "USA", "ZAF")  # fmt: skip


def parse_oecd_cli(content: bytes) -> Parsed:
    """Return `oecd:cli:<country>`: the amplitude-adjusted composite leading indicator,
    monthly, dated the 1st, from the SDMX csv file."""
    frame = pd.read_csv(io.BytesIO(content), dtype=str)
    need = ["REF_AREA", "FREQ", "MEASURE", "ADJUSTMENT", "METHODOLOGY", "TIME_PERIOD", "OBS_VALUE"]
    missing = [c for c in need if c not in frame.columns]
    if missing:
        raise DataError(f"oecd: layout changed: columns {missing} missing")
    keys = frame[["FREQ", "MEASURE", "ADJUSTMENT", "METHODOLOGY"]].drop_duplicates()
    if keys.shape[0] != 1 or keys.iloc[0].tolist() != ["M", "LI", "AA", "H"]:
        raise DataError(f"oecd: unexpected series in the file: {keys.to_dict('records')}")
    absent = sorted(set(OECD_CLI_COUNTRIES) - set(frame["REF_AREA"]))
    if absent:
        raise DataError(f"oecd: countries missing from the file: {absent}")
    out: Parsed = {}
    for code in OECD_CLI_COUNTRIES:
        part = frame[frame["REF_AREA"] == code].sort_values("TIME_PERIOD")
        dates = pd.DatetimeIndex(pd.to_datetime(part["TIME_PERIOD"], format="%Y-%m"))
        sid = f"oecd:cli:{code}"
        out[sid] = _series(dates, part["OBS_VALUE"].to_numpy(), sid).dropna()
    return out


def fetch_oecd(session: requests.Session) -> list[Download]:
    """Download every country's CLI from 1955 in one SDMX request (the API allows few calls
    an hour)."""
    params = {"startPeriod": "1955-01", "dimensionAtObservation": "AllDimensions",
              "format": "csvfile"}  # fmt: skip
    return [Download("oecd", "cli.csv", OECD_CLI_URL, get_bytes(session, OECD_CLI_URL, params))]


# --- Super Bowl results (a negative control, spec/08 §8.4 tier N) ----------------------------

SUPER_BOWL_PATH = Path("config/super_bowl.csv")
SUPER_BOWL_SOURCE = (
    "https://en.wikipedia.org/w/index.php?title=List_of_Super_Bowl_champions&oldid=1381077570"
)
# Koppett's rule: a win by a franchise from the original AFL "predicts" a down year. The ten
# AFL franchises by nickname (the Oilers became the Titans); every other nickname is an NFL
# franchise (including the pre-merger NFL teams moved to the AFC in 1970).
AFL_NICKNAMES = frozenset({"Bills", "Bengals", "Broncos", "Chargers", "Chiefs", "Dolphins",
                           "Jets", "Oilers", "Patriots", "Raiders", "Titans"})  # fmt: skip
NFL_NICKNAMES = frozenset({"49ers", "Bears", "Browns", "Buccaneers", "Cardinals", "Colts",
                           "Commanders", "Cowboys", "Eagles", "Falcons", "Giants", "Jaguars",
                           "Lions", "Packers", "Panthers", "Rams", "Ravens", "Redskins",
                           "Saints", "Seahawks", "Steelers", "Texans", "Vikings"})  # fmt: skip


def fetch_super_bowl(session: requests.Session) -> list[Download]:
    """Return the committed results file (`config/super_bowl.csv`, copied from the Wikipedia
    revision in `SUPER_BOWL_SOURCE`); one row is added after each game. No download."""
    del session  # the file is in the repository
    return [Download("sports", "super_bowl.csv", SUPER_BOWL_SOURCE, SUPER_BOWL_PATH.read_bytes())]


def parse_super_bowl(content: bytes) -> Parsed:
    """Return `sports:super_bowl`: 1.0 when the game was won by an original-AFL franchise, else
    0.0, dated the day of the game. Dates must rise strictly, both teams must have a known
    nickname and the winner must differ from the loser."""
    sid = "sports:super_bowl"
    frame = pd.read_csv(io.BytesIO(content), dtype=str)
    if list(frame.columns) != ["game", "date", "winner", "loser"]:
        raise DataError(f"{sid}: expected columns game,date,winner,loser")
    if frame.empty or frame.isna().any().any():
        raise DataError(f"{sid}: empty file or a blank cell")
    dates = pd.DatetimeIndex(pd.to_datetime(frame["date"], format="%Y-%m-%d"))
    if not dates.is_monotonic_increasing or not dates.is_unique:
        raise DataError(f"{sid}: game dates must rise strictly")
    values = []
    for winner, loser in zip(frame["winner"], frame["loser"], strict=True):
        nick = [t.rsplit(" ", 1)[-1] for t in (winner, loser)]
        unknown = [n for n in nick if n not in AFL_NICKNAMES | NFL_NICKNAMES]
        if unknown:
            raise DataError(f"{sid}: unknown team nickname {unknown[0]!r}")
        if winner == loser:
            raise DataError(f"{sid}: {winner} cannot beat itself")
        values.append(1.0 if nick[0] in AFL_NICKNAMES else 0.0)
    return {sid: pd.Series(values, index=dates, dtype="float64", name=sid)}


# Each source: how to download its files and how to parse their contents, in download order.
SOURCES: dict[str, tuple[Callable[[requests.Session], list[Download]], Callable[..., Parsed]]] = {
    "iacoviello": (fetch_iacoviello, parse_iacoviello),
    "epu": (fetch_epu, parse_epu),
    "philly_fed": (fetch_philly_fed, parse_philly_fed),
    "ludvigson": (fetch_ludvigson, parse_ludvigson),
    "fed_gsw": (fetch_fed_gsw, parse_gsw),
    "gfz": (fetch_gfz, parse_kp),
    "goyal": (fetch_goyal, parse_goyal),
    "barnichon": (fetch_barnichon, parse_barnichon),
    "ritter": (fetch_ritter, parse_ritter),
    "frbsf": (fetch_frbsf, parse_frbsf),
    "fed_fci": (fetch_fed_fci, parse_fci_g),
    "worldbank": (fetch_worldbank, parse_worldbank),
    "eia": (fetch_eia, parse_eia),
    "wsts": (fetch_wsts, parse_wsts),
    "nahb": (fetch_nahb, parse_nahb),
    "noaa": (fetch_noaa, parse_noaa),
    "dol": (fetch_dol, parse_ar539),
    "bls": (fetch_bls, parse_bls),
    "oecd": (fetch_oecd, parse_oecd_cli),
    "sports": (fetch_super_bowl, parse_super_bowl),
}
