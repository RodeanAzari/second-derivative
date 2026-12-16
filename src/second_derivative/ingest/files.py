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
VOLUME_FIELD = "volume"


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


def fetch_yahoo(ticker: str, actions: bool = False) -> Download:
    """Download a ticker's full daily history through yfinance, kept as yfinance's CSV. With
    `actions`, the file also has Dividends (per share, by ex-date) and Stock Splits."""
    import yfinance as yf  # slow import, needed only here

    frame = yf.download(
        ticker,
        period="max",
        interval="1d",
        auto_adjust=False,
        actions=actions,
        progress=False,
        multi_level_index=False,
    )
    if frame is None or frame.empty:
        raise DataError(f"yahoo:{ticker}: no data returned")
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker} (yfinance)"
    return Download("yahoo", f"{ticker}.csv", url, frame.to_csv().encode("utf-8"))


def parse_yahoo(content: bytes, ticker: str) -> Parsed:
    """Return open, high, low, close and volume as `yahoo:<ticker>:<field>`; non-positive
    values dropped (Yahoo gives the S&P 500's volume as 0 before 1950: unknown, not zero).
    Close is split-adjusted, not dividend-adjusted.

    When the file has a Dividends column (downloaded with actions), also, unadjusted for splits
    so that a later split never rewrites them: `close_unadjusted` (the price as traded that
    day), `dividend` (cash per share then, on ex-dates only: dividends plus the capital gains
    distributions funds report separately) and `split` (shares after per share
    before, on ex-dates only; 2.0 for 2-for-1). Yahoo adjusts every price and dividend before
    a split by its ratio; multiplying back by the ratios of the later splits undoes it."""
    frame = pd.read_csv(io.BytesIO(content))
    frame.columns = [str(c).strip().lower() for c in frame.columns]
    missing = {"date", *PRICE_FIELDS, VOLUME_FIELD} - set(frame.columns)
    if missing:
        raise DataError(f"yahoo:{ticker}: columns missing: {sorted(missing)}")
    dates = pd.to_datetime(frame["date"], format="%Y-%m-%d")
    out: Parsed = {}
    for field in (*PRICE_FIELDS, VOLUME_FIELD):
        sid = f"yahoo:{ticker}:{field}"
        values = _series(dates, frame[field], sid)
        out[sid] = values.where(values > 0)
    if "dividends" in frame.columns:
        splits = _series(dates, frame.get("stock splits", pd.Series(0.0, index=frame.index))
                         .fillna(0.0), f"yahoo:{ticker}:split")  # fmt: skip
        ratio = splits.where(splits > 0, 1.0)
        # product of the ratios of splits after each day (not on it)
        later = ratio[::-1].cumprod()[::-1].shift(-1, fill_value=1.0)
        close = out[f"yahoo:{ticker}:close"]
        out[f"yahoo:{ticker}:close_unadjusted"] = close * later
        cash = frame["dividends"].fillna(0.0)
        if "capital gains" in frame.columns:
            cash = cash + frame["capital gains"].fillna(0.0)
        dividend = _series(dates, cash, f"yahoo:{ticker}:dividend")
        out[f"yahoo:{ticker}:dividend"] = (dividend * later).where(dividend > 0)
        out[f"yahoo:{ticker}:split"] = splits.where(splits > 0)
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
    file = FRENCH_FILES.get(dataset, dataset)
    url = FRENCH_URL.format(dataset=file)
    return Download("french", f"{file}_CSV.zip", url, get_bytes(session, url))


_DATE8 = re.compile(r"^\d{8}$")
_DATE6 = re.compile(r"^\d{6}$")
_DATE4 = re.compile(r"^\d{4}$")
FRENCH_MISSING = (-99.99, -999.0)
# Files from which one named table is kept instead of the first (value-weighted) one.
FRENCH_TABLES = {
    "49_Industry_Portfolios": "Number of Firms in Portfolios",
    # Average market cap ($ millions) at the end of the previous month: the weight of the row's
    # month, used to value-weight multi-industry sectors (spec/09b).
    "49_Industry_Portfolios_avg_size": "Average Firm Size",
    # Annual: book equity for the last fiscal year ending in year t-1 over market equity at the
    # end of December t-1 (Fama-French), summed over the industry's firms; row t is dated
    # January 1 of t (spec/09b relative valuation).
    "49_Industry_Portfolios_be_me": "Sum of BE / Sum of ME",
    # Monthly value-weighted returns (%), with and without dividends: their gap is the dividend
    # yield, the second the price return for net issuance (phase 3b step 4b).
    "49_Industry_Portfolios_vw_monthly": "Average Value Weighted Returns -- Monthly",
    "49_Industry_Portfolios_Wout_Div_vw_monthly": "Average Value Weighted Returns -- Monthly",
}
# Datasets that are another table of a file stored under a different name.
FRENCH_FILES = {
    "49_Industry_Portfolios_avg_size": "49_Industry_Portfolios",
    "49_Industry_Portfolios_be_me": "49_Industry_Portfolios",
    "49_Industry_Portfolios_vw_monthly": "49_Industry_Portfolios",
    "49_Industry_Portfolios_Wout_Div_vw_monthly": "49_Industry_Portfolios_Wout_Div",
}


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
    named table instead, daily, monthly or annual; a monthly row (YYYYMM) is dated the month's
    first day, an annual row (YYYY) January 1. Missing values (-99.99, -999) are dropped.
    """
    lines = text.splitlines()
    start = _french_table_start(lines, dataset)
    columns = [c.strip() for c in lines[start - 1].split(",")][1:]
    if not columns or any(c == "" for c in columns):
        raise DataError(f"french:{dataset}: bad header line {lines[start - 1]!r}")
    first = lines[start].split(",")[0].strip()
    pattern, fmt = next(
        (
            (p, f)
            for p, f in ((_DATE8, "%Y%m%d"), (_DATE6, "%Y%m"), (_DATE4, "%Y"))
            if p.match(first)
        ),
        (_DATE8, "%Y%m%d"),
    )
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


# --- Margin debt: FINRA (1997 on) and the NYSE member-firm series (1959-2017) ------------------

FINRA_PAGE = "https://www.finra.org/rules-guidance/key-topics/margin-accounts/margin-statistics"
# NYSE stopped publishing after 2017; its Facts and Figures table survives in the Internet Archive
# (spec/11-data.md: "locate an archived copy and record its source").
NYSE_MARGIN_URL = (
    "http://web.archive.org/web/20180816232725/http://www.nyxdata.com:80/nysedata/asp/"
    "factbook/viewer_edition.asp?mode=tables&key=50&category=8"
)
FINRA_DEBIT = "Debit Balances in Customers' Securities Margin Accounts"
_FINRA_HREF = re.compile(r'href="([^"]*margin-statistics[^"]*\.xlsx)"')
_NYSE_YEAR = re.compile(
    r"Securities market credit \(\$ in mils\.\), (\d{4}) .*?End of month (.*?)"
    r"(?=Securities market credit \(\$ in mils\.\)|FRB Initial margin|$)"
)
_NYSE_MONTH = re.compile(
    r"(January|February|March|April|May|June|July|August|September|October|November|December)"
    r" \$([\d,]+)"
)
_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August",
           "September", "October", "November", "December")  # fmt: skip


def fetch_finra(session: requests.Session) -> Download:
    """Find the margin statistics workbook on FINRA's page and download it."""
    page = get_bytes(session, FINRA_PAGE).decode("utf-8", errors="replace")
    match = _FINRA_HREF.search(page)
    if match is None:
        raise DataError(f"finra: no margin-statistics .xlsx link on {FINRA_PAGE}")
    url = match.group(1)
    if url.startswith("/"):
        url = "https://www.finra.org" + url
    return Download("finra", "margin-statistics.xlsx", url, get_bytes(session, url))


def parse_finra_sheet(sheet: pd.DataFrame) -> pd.Series:
    """Return the monthly debit balances ($ millions), dated the month's first day."""
    header = [str(v).strip() for v in sheet.iloc[0]]
    if header[0] != "Year-Month" or FINRA_DEBIT not in header:
        raise DataError(f"finra: layout changed: header {header}")
    body = sheet.iloc[1:]
    ym = body.iloc[:, 0].astype(str).str.strip()
    if not ym.str.fullmatch(r"\d{4}-\d{2}").all():
        raise DataError("finra: a row's Year-Month is not YYYY-MM")
    dates = pd.to_datetime(ym + "-01", format="%Y-%m-%d")
    return _series(dates, body.iloc[:, header.index(FINRA_DEBIT)], "finra:margin_debt_finra")


def parse_finra(content: bytes) -> pd.Series:
    """Read the first sheet of FINRA's workbook and parse it."""
    sheet = pd.read_excel(io.BytesIO(content), sheet_name=0, header=None, engine="calamine")
    return parse_finra_sheet(sheet)


def fetch_nyse_margin(session: requests.Session) -> Download:
    """Download the archived NYSE margin debt table."""
    return Download("finra", "nyse_margin.html", NYSE_MARGIN_URL,
                    get_bytes(session, NYSE_MARGIN_URL))  # fmt: skip


def parse_nyse_margin(content: bytes) -> pd.Series:
    """Return NYSE member-firm margin debt ($ millions) by month from the archived table, dated
    the month's first day. Each year's table lists month names with the margin debt first."""
    text = html_text(content.decode("utf-8", errors="replace"))
    values: dict[pd.Timestamp, float] = {}
    for year, body in _NYSE_YEAR.findall(text):
        if not body.lower().startswith("margin debt"):
            raise DataError(f"finra: NYSE {year} table does not start with margin debt")
        for month, amount in _NYSE_MONTH.findall(body):
            when = pd.Timestamp(year=int(year), month=_MONTHS.index(month) + 1, day=1)
            if when in values:
                raise DataError(f"finra: NYSE table gives {when:%Y-%m} twice")
            values[when] = float(amount.replace(",", ""))
    if not values:
        raise DataError("finra: NYSE margin table not found in the archived page")
    s = pd.Series(values, dtype="float64", name="finra:margin_debt_nyse").sort_index()
    s.index = pd.DatetimeIndex(s.index).astype("datetime64[us]")
    return s


def html_text(page: str) -> str:
    """Return a page's text: tags removed, entities decoded, whitespace collapsed."""
    import html

    return html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", page))).strip()


def splice_margin(nyse: pd.Series, finra: pd.Series) -> pd.Series:
    """Return one margin debt series: the NYSE series through its last month, then FINRA's,
    scaled by NYSE / FINRA in that last month so the level does not jump at the join. Each
    FINRA value and the scale use only months published by then, so nothing looks ahead."""
    last = nyse.index.max()
    if last not in finra.index:
        raise DataError(f"finra: no FINRA value in {last:%Y-%m} to join the NYSE series")
    scale = float(nyse[last]) / float(finra[last])
    after = finra[finra.index > last] * scale
    out: pd.Series = pd.concat([nyse, after])
    return out.rename("finra:margin_debt")


def parse_margin(finra_xlsx: bytes, nyse_html: bytes) -> Parsed:
    """Return `finra:margin_debt` (spliced), `finra:margin_debt_nyse` and
    `finra:margin_debt_finra`."""
    nyse = parse_nyse_margin(nyse_html)
    finra = parse_finra(finra_xlsx)
    return {
        "finra:margin_debt": splice_margin(nyse, finra),
        "finra:margin_debt_nyse": nyse,
        "finra:margin_debt_finra": finra,
    }
