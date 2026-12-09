"""Read an Interactive Brokers Flex query report (XML) into a `Snapshot`.

Element and attribute names follow IBKR's Flex XML (FlexQueryResponse > FlexStatements >
FlexStatement > AccountInformation, EquitySummaryInBase, CashReport, OpenPositions); they are
checked against the owner's own report in phase 3c-ii step 1. Sections the query does not
include are left empty; unknown sections are ignored. Dates may be yyyyMMdd or yyyy-MM-dd.

The file comes from the owner's broker. Python's expat parser does not fetch external
entities and (expat >= 2.4.1) limits entity expansion, so no extra XML library is needed.
"""

import xml.etree.ElementTree as ET
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path

from second_derivative.errors import DataError
from second_derivative.positions.model import Account, Cash, Position, Snapshot

# CashReportCurrency rows that are totals, not a currency.
_CASH_TOTALS = {"BASE_SUMMARY"}


def _date(text: str) -> date:
    digits = text.replace("-", "")
    if len(digits) != 8 or not digits.isdigit():
        raise DataError(f"Flex report: unreadable date {text!r}")
    return date(int(digits[:4]), int(digits[4:6]), int(digits[6:]))


def _when(text: str) -> datetime:
    """`whenGenerated`, e.g. '20261209;101500' or '2026-12-09;10:15:00' (time zone not given)."""
    day, _, clock = text.partition(";")
    digits = clock.replace(":", "") or "000000"
    if len(digits) != 6 or not digits.isdigit():
        raise DataError(f"Flex report: unreadable time {text!r}")
    d = _date(day)
    return datetime(d.year, d.month, d.day, int(digits[:2]), int(digits[2:4]), int(digits[4:]))


def _num(el: ET.Element, name: str, where: str) -> float:
    text = el.get(name)
    if text is None or text.strip() == "":
        raise DataError(f"Flex report: {where} has no {name}")
    try:
        return float(text.replace(",", ""))
    except ValueError:
        raise DataError(f"Flex report: {where} has a non-numeric {name} {text!r}") from None


def _opt(el: ET.Element, name: str, conv: Callable[[str], object] = str) -> object:
    text = el.get(name)
    return None if text is None or text.strip() == "" else conv(text)


def parse(xml_text: str, account_key: Callable[[str], str]) -> Snapshot:
    """Return the snapshot in a Flex report. `account_key` turns an account id into the
    stored key (the id itself is never kept). Raises `DataError` naming the bad row."""
    try:
        root = ET.fromstring(xml_text)  # noqa: S314  # the owner's own broker file; see module docstring
    except ET.ParseError as exc:
        raise DataError(f"Flex report: not valid XML ({exc})") from None
    if root.tag != "FlexQueryResponse":
        raise DataError(f"Flex report: root element is {root.tag!r}, not FlexQueryResponse")
    statements = root.findall("./FlexStatements/FlexStatement")
    if not statements:
        raise DataError("Flex report: no FlexStatement (empty query or wrong file)")

    accounts: list[Account] = []
    positions: list[Position] = []
    cash: list[Cash] = []
    report_dates: set[date] = set()
    generated: list[datetime] = []
    for st in statements:
        raw_id = st.get("accountId")
        if not raw_id:
            raise DataError("Flex report: a FlexStatement has no accountId")
        key = account_key(raw_id)
        report_dates.add(_date(st.get("toDate", "")))
        generated.append(_when(st.get("whenGenerated", "")))

        info = st.find("AccountInformation")
        base = (info.get("currency") if info is not None else None) or ""
        if not base:
            raise DataError(
                f"Flex report: account {key} has no base currency (add AccountInformation)"
            )
        nav_rows = st.findall("./EquitySummaryInBase/EquitySummaryByReportDateInBase")
        net_liq = None
        if nav_rows:
            last = max(nav_rows, key=lambda r: _date(r.get("reportDate", "")))
            net_liq = _num(last, "total", f"account {key} equity summary")
        accounts.append(
            Account(
                account_key=key,
                base_currency=base,
                account_type=info.get("accountType") if info is not None else None,
                net_liquidation=net_liq,
            )
        )

        for i, row in enumerate(st.findall("./CashReport/CashReportCurrency"), start=1):
            currency = row.get("currency", "")
            if currency in _CASH_TOTALS:
                continue
            if not currency:
                raise DataError(f"Flex report: account {key} cash row {i} has no currency")
            cash.append(Cash(key, currency, _num(row, "endingCash", f"account {key} cash row {i}")))

        for i, row in enumerate(st.findall("./OpenPositions/OpenPosition"), start=1):
            if row.get("levelOfDetail", "SUMMARY") != "SUMMARY":
                continue  # lot rows repeat the summary row
            where = f"account {key} position row {i}"
            symbol, category, currency = (row.get(n, "") for n in ("symbol", "assetCategory",
                                                                     "currency"))  # fmt: skip
            if not (symbol and category and currency):
                raise DataError(f"Flex report: {where} lacks symbol, assetCategory or currency")
            positions.append(
                Position(
                    account_key=key,
                    symbol=symbol,
                    asset_category=category,
                    sub_category=row.get("subCategory") or None,
                    listing_exchange=row.get("listingExchange") or None,
                    currency=currency,
                    quantity=_num(row, "position", where),
                    multiplier=float(row.get("multiplier") or 1.0),
                    mark_price=_num(row, "markPrice", where),
                    position_value=_num(row, "positionValue", where),
                    fx_to_base=_num(row, "fxRateToBase", where),
                    underlying_symbol=row.get("underlyingSymbol") or None,
                    strike=_opt(row, "strike", float),  # type: ignore[arg-type]  # conv=float
                    expiry=_opt(row, "expiry", _date),  # type: ignore[arg-type]  # conv=_date
                    put_call=row.get("putCall") or None,
                )
            )

    if len(report_dates) != 1:
        raise DataError(f"Flex report: statements end on different dates {sorted(report_dates)}")
    return Snapshot(
        report_date=report_dates.pop(),
        generated_at=max(generated),
        accounts=tuple(accounts),
        positions=tuple(positions),
        cash=tuple(cash),
    )


def read(path: Path, account_key: Callable[[str], str]) -> Snapshot:
    """Return the snapshot in the Flex report file at `path` (see `parse`)."""
    return parse(path.read_text(encoding="utf-8"), account_key)
