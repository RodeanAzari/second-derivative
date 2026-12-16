"""Price histories of the owner's holdings and of the factors they are measured against
(phase 3c-ii step 3; spec/09c "Mapping each holding to risk factors").

Which tickers the owner holds is personal data, so their histories live in a private store,
`data/private/positions/history/holdings.duckdb`, encrypted by DuckDB under a key derived from
`POSITIONS_KEY`, with the same schema, stamping and `asof()` as the market store (CLAUDE.md
§2 rules 1 and 6). Raw downloads are kept encrypted beside it, named by checksum. The factor
series downloaded here (TSX, sector ETFs, BTC, USD/CAD) are public but live in the same store:
adding them to the market store would invalidate its score cache. The S&P 500, the 10-year
yield and the Baa spread are read from the market store.

Returns are total returns: close (split-adjusted) plus the dividend on its ex-date. Prices are
Yahoo's (prototype only, §0 decision 3). Only stocks and ETFs are mapped here; options, bonds,
futures and crypto holdings come in steps 7-9.
"""

import hashlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
import structlog

from second_derivative.errors import ConfigError, DataError
from second_derivative.ingest.config import DatasetConfig
from second_derivative.positions import vault
from second_derivative.positions.model import Snapshot
from second_derivative.store.asof import asof
from second_derivative.store.schema import migrate

HISTORY_DIR = "history"
STORE_NAME = "holdings.duckdb"
MAPPING_FILE = Path("mapping") / "holdings.enc"

# Yahoo's sector names -> the SPDR sector ETF used as the sector factor (spec/09c).
SECTOR_ETFS = {
    "Basic Materials": "XLB",
    "Communication Services": "XLC",
    "Consumer Cyclical": "XLY",
    "Consumer Defensive": "XLP",
    "Energy": "XLE",
    "Financial Services": "XLF",
    "Healthcare": "XLV",
    "Industrials": "XLI",
    "Real Estate": "XLRE",
    "Technology": "XLK",
    "Utilities": "XLU",
}
TSX = "XIC.TO"  # iShares S&P/TSX Capped Composite: the TSX factor with dividends (from 2001)
BTC = "BTC-USD"
FACTOR_TICKERS = (TSX, BTC, *sorted(SECTOR_ETFS.values()))
USDCAD = "fred:DEXCAUS"  # Canadian dollars per US dollar, noon buying rate (H.10, weekly)
FX_DATASET = DatasetConfig(
    source="fred", dataset="DEXCAUS", frequency="daily", lag_days=7,
    note="Canadian dollars per US dollar; H.10 posts each week's rates the next Monday",
)  # fmt: skip

FX_STALE_DAYS = 10  # a rate older than this is not carried forward (CLAUDE.md §5 staleness)

# Market-store series (read there, not downloaded here).
UST10 = "fred:DGS10"
BAA_SPREAD = "fred:BAA10Y"

# IBKR listing exchanges -> (country, Yahoo suffix).
US_EXCHANGES = {"NYSE", "NASDAQ", "ARCA", "AMEX", "BATS", "BYX", "IEX", "NYSENAT", "PINK"}
CA_SUFFIX = {"TSE": ".TO", "VENTURE": ".V", "NEO": ".NE", "AEQLIT": ".NE"}


def folder(data_dir: Path) -> Path:
    """Return the private history folder (inside the positions folder, so `delete` removes it)."""
    return vault.folder(data_dir) / HISTORY_DIR


def connect(data_dir: Path, secret: str) -> duckdb.DuckDBPyConnection:
    """Open (or create) the encrypted private store, migrated; `ConfigError` if `secret` is not
    the key it was created with."""
    target = folder(data_dir)
    target.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = str(target / STORE_NAME).replace("'", "''")
    key = hashlib.sha256(b"second-derivative/holdings-store/" + secret.encode("ascii")).hexdigest()
    con = duckdb.connect()
    try:
        con.execute(f"ATTACH '{path}' AS holdings (ENCRYPTION_KEY '{key}')")
    except duckdb.Error:
        con.close()
        raise ConfigError(
            f"{STORE_NAME}: cannot open (wrong POSITIONS_KEY or altered file)"
        ) from None
    con.execute("USE holdings")
    migrate(con)
    return con


@dataclass(frozen=True)
class Holding:
    """One stock or ETF held, mapped to its price source and factors."""

    symbol: str  # the broker's symbol
    listing_exchange: str | None
    asset_class: str  # "stock" or "etf"
    currency: str
    yahoo: str | None  # Yahoo ticker; None = unknown (set one with `sd positions map`)
    country: str | None  # "US" or "CA"
    market: str  # "sp500" or "tsx"
    sector: str | None  # SPDR sector ETF; None for ETFs (measured by their own history) or unknown
    sector_source: str  # "override", "yahoo", "etf" or "unknown"


def yahoo_symbol(symbol: str, listing_exchange: str | None) -> tuple[str | None, str | None]:
    """Return (Yahoo ticker, country) for an IBKR symbol and listing exchange, or (None, None)
    when the exchange is not one this knows. Share classes: 'BRK B' -> 'BRK-B',
    'RCI.B' on TSE -> 'RCI-B.TO'."""
    base = symbol.strip().replace(" ", "-").replace(".", "-")
    exchange = (listing_exchange or "").upper()
    if exchange in US_EXCHANGES:
        return base, "US"
    if exchange in CA_SUFFIX:
        return base + CA_SUFFIX[exchange], "CA"
    return None, None


@dataclass(frozen=True)
class Mapping:
    """The owner's overrides (`sd positions map`) and the sectors looked up on Yahoo, kept
    encrypted. Keys: the broker symbol for overrides, the Yahoo ticker for sectors."""

    yahoo: dict[str, str]
    sector: dict[str, str | None]
    yahoo_sector: dict[str, str | None]


def _names(data: dict[str, object], key: str) -> dict[str, str | None]:
    table = data.get(key, {})
    if not isinstance(table, dict) or not all(
        isinstance(k, str) and (v is None or isinstance(v, str)) for k, v in table.items()
    ):
        raise DataError(f"mapping: '{key}' is not a table of names")
    return dict(table)


def load_mapping(data_dir: Path, secret: str) -> Mapping:
    """Return the stored mapping (empty if none yet)."""
    path = vault.folder(data_dir) / MAPPING_FILE
    if not path.exists():
        return Mapping({}, {}, {})
    data = vault.read_record(path, secret)
    yahoo = {k: v for k, v in _names(data, "yahoo").items() if v is not None}
    return Mapping(yahoo, _names(data, "sector"), _names(data, "yahoo_sector"))


def save_mapping(mapping: Mapping, data_dir: Path, secret: str) -> None:
    """Encrypt and write the mapping (replacing the previous one: it is settings, not data)."""
    path = vault.folder(data_dir) / MAPPING_FILE
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    vault.write_record(
        path,
        {"yahoo": mapping.yahoo, "sector": mapping.sector, "yahoo_sector": mapping.yahoo_sector},
        secret,
    )


def holdings(snapshot: Snapshot, mapping: Mapping) -> list[Holding]:
    """Return the snapshot's stocks and ETFs (one row per symbol and exchange, across accounts)
    mapped to their Yahoo ticker, country, market factor and sector factor."""
    seen: dict[tuple[str, str | None], Holding] = {}
    for p in snapshot.positions:
        if p.asset_category != "STK" or (p.symbol, p.listing_exchange) in seen:
            continue
        etf = (p.sub_category or "").upper() == "ETF"
        yahoo, country = yahoo_symbol(p.symbol, p.listing_exchange)
        if p.symbol in mapping.yahoo:
            yahoo = mapping.yahoo[p.symbol]
            country = "CA" if yahoo.endswith((".TO", ".V", ".NE")) else "US"
        if p.symbol in mapping.sector:
            sector, source = mapping.sector[p.symbol], "override"
        elif etf:
            sector, source = None, "etf"
        elif yahoo is not None and mapping.yahoo_sector.get(yahoo):
            sector, source = mapping.yahoo_sector[yahoo], "yahoo"
        else:
            sector, source = None, "unknown"
        seen[(p.symbol, p.listing_exchange)] = Holding(
            symbol=p.symbol,
            listing_exchange=p.listing_exchange,
            asset_class="etf" if etf else "stock",
            currency=p.currency,
            yahoo=yahoo,
            country=country,
            market="tsx" if country == "CA" else "sp500",
            sector=sector,
            sector_source=source,
        )
    return sorted(seen.values(), key=lambda h: h.symbol)


def sector_etf(yahoo_sector_name: str | None) -> str | None:
    """Return the SPDR ETF for one of Yahoo's sector names, None if unknown."""
    return SECTOR_ETFS.get(yahoo_sector_name or "")


def lookup_sector(yahoo: str) -> str | None:
    """Return the SPDR sector ETF for a stock from Yahoo's profile (network), None if Yahoo
    has no sector or the lookup fails (logged by error type only: the ticker is private)."""
    import yfinance as yf  # slow import, needed only here

    try:
        info = yf.Ticker(yahoo).info
    except Exception as exc:  # yfinance raises many types; the sector is then unknown
        structlog.get_logger(__name__).warning("sector lookup failed", error=type(exc).__name__)
        return None
    return sector_etf(info.get("sector") if isinstance(info, dict) else None)


def price_datasets(tickers: Iterable[str]) -> list[DatasetConfig]:
    """Return a Yahoo dataset per ticker for `ingest.jobs.run_dataset` (public at the close)."""
    return [
        DatasetConfig(
            source="yahoo",
            dataset=t,
            frequency="daily",
            lag_days=0,
            note="private store: holding or factor price",
        )
        for t in sorted(set(tickers))
    ]


def _on_closes(events: pd.Series, days: pd.DatetimeIndex, empty: float, how: str) -> pd.Series:
    """Return `events` (by ex-date) gathered onto the first close on or after each ex-date,
    combined by `how` ("sum" or "prod"); `empty` on days with none. Events after the last
    close are not yet in any return."""
    slot = days.searchsorted(events.index)
    inside = slot < len(days)
    grouped = events[inside].groupby(slot[inside]).agg(how)
    return pd.Series(grouped.reindex(range(len(days)), fill_value=empty).to_numpy(), index=days)


def total_return(con: duckdb.DuckDBPyConnection, ticker: str, as_of: date) -> pd.Series:
    """Return the ticker's daily total returns (fractions, local currency) known on `as_of`,
    indexed by its trading days after the first. From unadjusted prices:
    split x (close + dividend) / previous close - 1, where split and dividend cover every
    ex-date since the previous stored close (a day missing from the source gives one return
    over the gap). Unadjusted values never change when a later split is downloaded, so a
    split cannot put a fake jump into an as-of history."""
    close = asof(con, f"yahoo:{ticker}:close_unadjusted", as_of)["value"]
    if close.empty:
        raise DataError(f"no prices stored for {ticker} as of {as_of}")
    dividend = asof(con, f"yahoo:{ticker}:dividend", as_of)["value"]
    split = asof(con, f"yahoo:{ticker}:split", as_of)["value"]
    days = pd.DatetimeIndex(close.index)
    paid_on = _on_closes(dividend, days, 0.0, "sum")
    ratio_on = _on_closes(split, days, 1.0, "prod")
    out: pd.Series = (ratio_on * (close + paid_on) / close.shift(1) - 1.0).iloc[1:]
    out.name = ticker
    return out


def in_cad(returns: pd.Series, currency: str, usdcad: pd.Series) -> pd.Series:
    """Return local-currency daily `returns` as Canadian-dollar returns. `usdcad` is CAD per
    USD by date; each day uses the latest rate dated on or before it, at most
    `FX_STALE_DAYS` old (the H.10 rate is New York noon, not the close). The first day, and
    days without a fresh rate on both ends, are dropped."""
    if currency == "CAD":
        return returns
    if currency != "USD":
        raise DataError(f"currency {currency} is not supported yet (CAD and USD only)")
    rate = usdcad.dropna().sort_index()
    on_day = rate.reindex(returns.index, method="ffill",
                          tolerance=pd.Timedelta(days=FX_STALE_DAYS))  # fmt: skip
    out: pd.Series = ((1.0 + returns) * (on_day / on_day.shift(1)) - 1.0).dropna()
    out.name = returns.name
    return out


def history_span(con: duckdb.DuckDBPyConnection, series_id: str, as_of: date) -> tuple[
        date | None, date | None, int]:  # fmt: skip
    """Return (first date, last date, days) of a series known on `as_of`."""
    values = asof(con, series_id, as_of)["value"]
    if values.empty:
        return None, None, 0
    return values.index[0].date(), values.index[-1].date(), len(values)


def factor_series(
    market_con: duckdb.DuckDBPyConnection,
    private_con: duckdb.DuckDBPyConnection,
    as_of: date,
    sp500_returns: Callable[[duckdb.DuckDBPyConnection, date], pd.Series],
) -> dict[str, pd.Series]:
    """Return each factor known on `as_of`: daily total returns (local currency) of the S&P 500
    (`sp500_returns`, the 3c-i proxy), the TSX ETF, the sector ETFs and BTC; daily changes in
    the 10-year yield and the Baa spread (percentage points); USD/CAD returns. A factor with no
    stored history is an empty series."""
    out: dict[str, pd.Series] = {"sp500": sp500_returns(market_con, as_of).dropna()}
    for ticker in FACTOR_TICKERS:
        try:
            out[ticker] = total_return(private_con, ticker, as_of)
        except DataError:
            out[ticker] = pd.Series(dtype="float64", name=ticker)
    for name, series_id in (("ust10_change", UST10), ("baa_spread_change", BAA_SPREAD)):
        out[name] = asof(market_con, series_id, as_of)["value"].diff().dropna().rename(name)
    fx = asof(private_con, USDCAD, as_of)["value"]
    out["usdcad"] = (fx / fx.shift(1) - 1.0).dropna().rename("usdcad")
    return out
