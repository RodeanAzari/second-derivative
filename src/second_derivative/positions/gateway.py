"""Read each account's margin figures from IBKR's Client Portal Gateway (3c-ii step 2).

Activity Flex has no margin section, so the maintenance requirement and excess liquidity come
from the Web API's read-only portfolio endpoints, through the gateway the owner runs and logs
into on their own machine (default `https://localhost:5000/v1/api`). Two GETs, as IBKR and the
open-source `ibind` client describe them: `portfolio/accounts` (must come first) and
`portfolio/{accountId}/summary`, whose fields are objects with `amount`, `currency`,
`isNull` and `timestamp`. Nothing here calls the `iserver` (trading) namespace or any order
endpoint (CLAUDE.md §2 rule 11).

The gateway serves a self-signed certificate, so the CLI does not verify it; that is allowed
only for a loopback address (`gateway_url` refuses any other host), so the token-bearing
session never leaves the machine. Account ids are replaced by the vault's keyed stand-in
before anything is kept, printed or put in an error. Every call goes to the audit log.
"""

import json
from collections.abc import Callable, Mapping
from datetime import datetime
from urllib.parse import urlparse

from second_derivative.errors import DataError
from second_derivative.positions.model import AccountMargin, MarginReading

ACCOUNTS_PATH = "portfolio/accounts"
SUMMARY_PATH = "portfolio/{}/summary"
LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}

# Summary keys, as the Web API names them (whole account, not one segment).
NET_LIQUIDATION = "netliquidation"
MAINTENANCE = "maintmarginreq"
EXCESS_LIQUIDITY = "excessliquidity"

# (url) -> response body. The CLI passes a GET on a session that skips the certificate check.
Get = Callable[[str], str]
Audit = Callable[[str, str], None]


def gateway_url(url: str) -> str:
    """Return `url` without a trailing slash; `DataError` unless it is https on a loopback
    address (the certificate is not checked, so it must stay on this machine)."""
    parts = urlparse(url)
    if parts.scheme != "https" or parts.hostname not in LOOPBACK_HOSTS:
        raise DataError(
            "IBKR_GATEWAY_URL must be https on localhost or 127.0.0.1 (the gateway's "
            "self-signed certificate is accepted only on this machine)"
        )
    return url.rstrip("/")


def _json(body: str, what: str) -> object:
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        raise DataError(f"IBKR gateway: {what} reply is not JSON") from None


def _figure(summary: Mapping[str, object], key: str, where: str) -> float | None:
    """Return the field's `amount`; None if absent or `isNull`."""
    field = summary.get(key)
    if field is None:
        return None
    if not isinstance(field, dict):
        raise DataError(f"IBKR gateway: {where} {key} is not an object")
    if field.get("isNull") is True or field.get("amount") is None:
        return None
    amount = field["amount"]
    if isinstance(amount, bool) or not isinstance(amount, int | float):
        raise DataError(f"IBKR gateway: {where} {key} amount is not a number")
    return float(amount)


def read_margin(
    base_url: str,
    get: Get,
    audit: Audit,
    account_key: Callable[[str], str],
    read_at: datetime,
) -> MarginReading:
    """Return the margin figures of every account the gateway session can see, read at
    `read_at`. Raises `DataError` naming the account by its stand-in, never its id."""
    base = gateway_url(base_url)
    try:
        accounts = _json(get(f"{base}/{ACCOUNTS_PATH}"), "accounts")
    except DataError:
        audit(ACCOUNTS_PATH, "error")
        raise
    audit(ACCOUNTS_PATH, "ok")
    if not isinstance(accounts, list) or not accounts:
        raise DataError("IBKR gateway: no accounts (is the gateway logged in?)")

    rows = []
    for entry in accounts:
        raw_id = entry.get("accountId") or entry.get("id") if isinstance(entry, dict) else None
        if not isinstance(raw_id, str) or not raw_id:
            raise DataError("IBKR gateway: an account entry has no accountId")
        key = account_key(raw_id)
        where = f"account {key}"
        try:
            summary = _json(get(f"{base}/{SUMMARY_PATH.format(raw_id)}"), "summary")
        except DataError as exc:
            audit(SUMMARY_PATH, "error")
            raise DataError(str(exc).replace(raw_id, key)) from None
        audit(SUMMARY_PATH, "ok")
        if not isinstance(summary, dict):
            raise DataError(f"IBKR gateway: {where} summary is not an object")
        currencies = {
            f.get("currency") for f in summary.values() if isinstance(f, dict) and f.get("currency")
        }
        currency = next(iter(currencies)) if len(currencies) == 1 else entry.get("currency")
        if not isinstance(currency, str) or not currency:
            raise DataError(f"IBKR gateway: {where} summary does not say its currency")
        rows.append(
            AccountMargin(
                account_key=key,
                currency=currency,
                net_liquidation=_figure(summary, NET_LIQUIDATION, where),
                maintenance_requirement=_figure(summary, MAINTENANCE, where),
                excess_liquidity=_figure(summary, EXCESS_LIQUIDITY, where),
            )
        )
    return MarginReading(read_at=read_at, accounts=tuple(rows))
