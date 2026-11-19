"""Download and parse the file-based sources: Yahoo prices, Cboe, Shiller, Fed EBP, Ken French.

Each `parse_*` is a pure function from file bytes to `{series_id: values by period date}`.
"""

import io
import re
import zipfile

import pandas as pd
import requests

from second_derivative.errors import DataError
from second_derivative.ingest.http import get_bytes
from second_derivative.ingest.raw import Download

Parsed = dict[str, pd.Series]

CBOE_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{dataset}_History.csv"
EBP_URL = "https://www.federalreserve.gov/econres/notes/feds-notes/ebp_csv.csv"
SHILLER_PAGE = "https://shillerdata.com/"
FRENCH_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{dataset}_CSV.zip"
PRICE_FIELDS = ("open", "high", "low", "close")


def _series(index: pd.Series, values: pd.Series, series_id: str) -> pd.Series:
    out = pd.Series(
        pd.to_numeric(values, errors="raise").astype("float64").to_numpy(),
        index=pd.DatetimeIndex(index).astype("datetime64[us]"),
        name=series_id,
    )
    if out.index.has_duplicates:
        raise DataError(f"{series_id}: the file gives some dates twice")
    return out.sort_index()


# --- Yahoo (prototype only; CLAUDE.md §0 decision 3) ------------------------------------------


def fetch_yahoo(ticker: str) -> Download:
    """Download a ticker's full daily history through yfinance, kept as yfinance's CSV."""
    import yfinance as yf  # slow import, needed only here

    frame = yf.download(
        ticker,
        period="max",
        interval="1d",
        auto_adjust=False,
        actions=False,
        progress=False,
        multi_level_index=False,
    )
    if frame is None or frame.empty:
        raise DataError(f"yahoo:{ticker}: no data returned")
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker} (yfinance)"
    return Download("yahoo", f"{ticker}.csv", url, frame.to_csv().encode("utf-8"))


def parse_yahoo(content: bytes, ticker: str) -> Parsed:
    """Return open, high, low and close as `yahoo:<ticker>:<field>`; non-positive prices dropped."""
    frame = pd.read_csv(io.BytesIO(content))
    frame.columns = [str(c).strip().lower() for c in frame.columns]
    missing = {"date", *PRICE_FIELDS} - set(frame.columns)
    if missing:
        raise DataError(f"yahoo:{ticker}: columns missing: {sorted(missing)}")
    dates = pd.to_datetime(frame["date"], format="%Y-%m-%d")
    out: Parsed = {}
    for field in PRICE_FIELDS:
        sid = f"yahoo:{ticker}:{field}"
        values = _series(dates, frame[field], sid)
        out[sid] = values.where(values > 0)
    return out


# --- Cboe -------------------------------------------------------------------------------------


def fetch_cboe(session: requests.Session, dataset: str) -> Download:
    """Download one Cboe index history CSV."""
    url = CBOE_URL.format(dataset=dataset)
    return Download("cboe", f"{dataset}_History.csv", url, get_bytes(session, url))


def parse_cboe(content: bytes, dataset: str) -> Parsed:
    """Return the daily close as `cboe:<dataset>` (the CLOSE column, or the single value column)."""
    frame = pd.read_csv(io.BytesIO(content))
    frame.columns = [str(c).strip().upper() for c in frame.columns]
    if "DATE" not in frame.columns:
        raise DataError(f"cboe:{dataset}: no DATE column")
    if "CLOSE" in frame.columns:
        column = "CLOSE"
    elif dataset.upper() in frame.columns and len(frame.columns) == 2:
        column = dataset.upper()
    else:
        raise DataError(f"cboe:{dataset}: no close column in {list(frame.columns)}")
    dates = pd.to_datetime(frame["DATE"], format="%m/%d/%Y")
    sid = f"cboe:{dataset}"
    return {sid: _series(dates, frame[column], sid)}


# --- Fed excess bond premium --------------------------------------------------------------------


def fetch_ebp(session: requests.Session) -> Download:
    """Download the Fed's excess bond premium CSV (its whole history revises each month)."""
    return Download("fed_ebp", "ebp_csv.csv", EBP_URL, get_bytes(session, EBP_URL))


def parse_ebp(content: bytes) -> Parsed:
    """Return `fed_ebp:ebp`, `fed_ebp:gz_spread` and `fed_ebp:est_prob`, monthly."""
    frame = pd.read_csv(io.BytesIO(content))
    expected = {"date", "gz_spread", "ebp", "est_prob"}
    if set(frame.columns) != expected:
        raise DataError(f"fed_ebp: columns {list(frame.columns)}, expected {sorted(expected)}")
    dates = pd.to_datetime(frame["date"], format="%Y-%m-%d")
    return {
        f"fed_ebp:{name}": _series(dates, frame[name], f"fed_ebp:{name}")
        for name in ("ebp", "gz_spread", "est_prob")
    }


# --- Shiller ie_data.xls --------------------------------------------------------------------------

# Column of each dataset in the "Data" sheet, checked against the header text below it.
SHILLER_COLUMNS = {
    "price": (1, "P"),
    "dividend": (2, "D"),
    "earnings": (3, "E"),
    "cpi": (4, "CPI"),
    "gs10": (6, "Rate GS10"),
    "cape": (12, "CAPE"),
}
_SHILLER_HEADER_ROW = 7
_SHILLER_HREF = re.compile(r'href="((?:https?:)?//[^"]+/ie_data\.xls[^"]*)"')


def fetch_shiller(session: requests.Session) -> Download:
    """Find the current ie_data.xls link on shillerdata.com and download it."""
    page = get_bytes(session, SHILLER_PAGE).decode("utf-8", errors="replace")
    match = _SHILLER_HREF.search(page)
    if match is None:
        raise DataError(f"shiller: no ie_data.xls link on {SHILLER_PAGE}")
    url = match.group(1).replace("&amp;", "&")
    if url.startswith("//"):
        url = "https:" + url
    return Download("shiller", "ie_data.xls", url, get_bytes(session, url))


def shiller_period(code: float) -> pd.Timestamp:
    """Return the first day of the month that Shiller's date code (e.g. 2026.1 = Oct) means."""
    year = int(code)
    month = round((code - year) * 100)
    if not 1 <= month <= 12:
        raise DataError(f"shiller: bad date code {code}")
    return pd.Timestamp(year=year, month=month, day=1)


def parse_shiller_sheet(sheet: pd.DataFrame) -> Parsed:
    """Return `shiller:<dataset>` series from the raw "Data" sheet (no header parsing by pandas)."""
    header = sheet.iloc[_SHILLER_HEADER_ROW]
    if str(header.iloc[0]).strip() != "Date":
        raise DataError("shiller: layout changed: no 'Date' header in column A")
    for name, (col, label) in SHILLER_COLUMNS.items():
        if str(header.iloc[col]).strip() != label:
            raise DataError(f"shiller: layout changed: column {col} is not {label!r} ({name})")
    body = sheet.iloc[_SHILLER_HEADER_ROW + 1 :]
    codes = pd.to_numeric(body.iloc[:, 0], errors="coerce")
    body = body[codes.notna()]  # footnote rows have no date code
    dates = pd.Series([shiller_period(float(c)) for c in codes.dropna()])
    out: Parsed = {}
    for name, (col, _) in SHILLER_COLUMNS.items():
        values = pd.to_numeric(body.iloc[:, col], errors="coerce")
        out[f"shiller:{name}"] = _series(dates, values.reset_index(drop=True), f"shiller:{name}")
    return out


def parse_shiller(content: bytes) -> Parsed:
    """Read the "Data" sheet of ie_data.xls and parse it."""
    sheet = pd.read_excel(io.BytesIO(content), sheet_name="Data", header=None, engine="calamine")
    return parse_shiller_sheet(sheet)


# --- Ken French Data Library ------------------------------------------------------------------


def fetch_french(session: requests.Session, dataset: str) -> Download:
    """Download one zipped CSV from the Ken French Data Library."""
    url = FRENCH_URL.format(dataset=dataset)
    return Download("french", f"{dataset}_CSV.zip", url, get_bytes(session, url))


_DATE8 = re.compile(r"^\d{8}$")
_DATE6 = re.compile(r"^\d{6}$")
FRENCH_MISSING = (-99.99, -999.0)
# Files from which one named table is kept instead of the first (value-weighted) one.
FRENCH_TABLES = {"49_Industry_Portfolios": "Number of Firms in Portfolios"}


def _french_table_start(lines: list[str], dataset: str) -> int:
    """Return the index of the first data row of the table this dataset keeps."""
    title = FRENCH_TABLES.get(dataset)
    if title is not None:
        at = next((i for i, line in enumerate(lines) if line.strip() == title), None)
        if at is None or at + 2 >= len(lines):
            raise DataError(f"french:{dataset}: table {title!r} not found")
        return at + 2
    start = next(
        (i for i, line in enumerate(lines) if _DATE8.match(line.split(",")[0].strip())), None
    )
    if start is None or start == 0:
        raise DataError(f"french:{dataset}: no daily table found")
    heading = " ".join(lines[max(0, start - 4) : start - 1])
    if "Industry" in dataset and "Value Weighted" not in heading:
        raise DataError(f"french:{dataset}: first table is not value-weighted")
    return start


def parse_french_csv(text: str, dataset: str) -> Parsed:
    """Return one table of a French CSV as `french:<dataset>:<column>`.

    By default the first table, which must be daily (the value-weighted returns of the industry
    files, in percent; the factor file has one table). For datasets in `FRENCH_TABLES`, the
    named table instead, daily or monthly; a monthly row (YYYYMM) is dated the month's first
    day. Missing values (-99.99, -999) are dropped.
    """
    lines = text.splitlines()
    start = _french_table_start(lines, dataset)
    columns = [c.strip() for c in lines[start - 1].split(",")][1:]
    if not columns or any(c == "" for c in columns):
        raise DataError(f"french:{dataset}: bad header line {lines[start - 1]!r}")
    first = lines[start].split(",")[0].strip()
    pattern, fmt = (_DATE6, "%Y%m") if _DATE6.match(first) else (_DATE8, "%Y%m%d")
    rows: list[list[str]] = []
    for line in lines[start:]:
        fields = [f.strip() for f in line.split(",")]
        if not pattern.match(fields[0]):
            break
        if len(fields) != len(columns) + 1:
            raise DataError(f"french:{dataset}: row has {len(fields)} fields: {line!r}")
        rows.append(fields)
    if not rows:
        raise DataError(f"french:{dataset}: the table has no rows")
    frame = pd.DataFrame(rows, columns=["date", *columns])
    dates = pd.to_datetime(frame["date"], format=fmt)
    out: Parsed = {}
    for column in columns:
        values = pd.to_numeric(frame[column], errors="raise").astype("float64")
        values = values.mask(values.isin(FRENCH_MISSING))
        sid = f"french:{dataset}:{column}"
        out[sid] = _series(dates, values, sid)
    return out


def parse_french(content: bytes, dataset: str) -> Parsed:
    """Unzip the single CSV in a French zip file and parse it."""
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        if len(names) != 1:
            raise DataError(f"french:{dataset}: expected one CSV in the zip, found {names}")
        text = archive.read(names[0]).decode("latin-1")
    return parse_french_csv(text, dataset)
