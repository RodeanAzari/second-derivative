"""Download and parse the research-file sources of wave 1, batch 4 (spec/08 §8.4).

Iacoviello (geopolitical risk, trade policy uncertainty), policyuncertainty.com (equity market
volatility tracker, monetary policy uncertainty), the Philadelphia Fed (partisan conflict),
Ludvigson (macro and financial uncertainty), the Fed's Gurkaynak-Sack-Wright yield curve and
GFZ Potsdam (the geomagnetic Ap index). Each `parse_*` is a pure function from the file (or its
sheet, read without a header) to `{series_id: values by period date}`; a changed layout fails
loudly instead of being guessed at.
"""

import io
import re
import zipfile
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
import requests

from second_derivative.errors import DataError
from second_derivative.ingest.http import get_bytes
from second_derivative.ingest.raw import Download

Parsed = dict[str, pd.Series]

GPR_URL = "https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls"
TPU_URL = "https://www.matteoiacoviello.com/tpu_files/tpu_web_latest.xlsx"
EMV_URL = "https://www.policyuncertainty.com/media/EMV_Data.xlsx"
MPU_URL = "https://www.policyuncertainty.com/media/US_MPU_Monthly.xlsx"
PCI_URL = (
    "https://www.philadelphiafed.org/-/media/frbp/assets/data-visualizations/partisan-conflict.xlsx"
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


def fetch_philly_fed(session: requests.Session) -> list[Download]:
    """Download the partisan conflict file."""
    return [Download("philly_fed", "partisan-conflict.xlsx", PCI_URL, get_bytes(session, PCI_URL))]


def parse_philly_fed(pci: bytes) -> Parsed:
    """Parse the partisan conflict file."""
    return parse_pci_sheet(_read_sheet(pci))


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


# Each source: how to download its files and how to parse their contents, in download order.
SOURCES: dict[str, tuple[Callable[[requests.Session], list[Download]], Callable[..., Parsed]]] = {
    "iacoviello": (fetch_iacoviello, parse_iacoviello),
    "epu": (fetch_epu, parse_epu),
    "philly_fed": (fetch_philly_fed, parse_philly_fed),
    "ludvigson": (fetch_ludvigson, parse_ludvigson),
    "fed_gsw": (fetch_fed_gsw, parse_gsw),
    "gfz": (fetch_gfz, parse_kp),
}
