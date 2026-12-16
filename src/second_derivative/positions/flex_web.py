"""Fetch the owner's Flex query report from IBKR's Flex Web Service (phase 3c-ii step 2).

Two read-only calls, as IBKR documents them (version 3): `SendRequest?t=<token>&q=<query
id>&v=3` asks for the report and answers with a reference code and the address to collect it
from; `GetStatement?t=<token>&q=<reference code>&v=3` returns the report itself, or error 1019
("statement generation in progress") until it is ready. The token can only run the owner's
saved Flex queries; nothing here can place an order or move money (CLAUDE.md §2 rule 11).

The token lives only in `.env` (`IBKR_FLEX_TOKEN`) and in memory: it is never logged, never
written to the audit log and scrubbed from any broker message we repeat. Every call is
appended to `data/private/broker_audit.jsonl` (when, endpoint, result; no payload, §15b).
"""

import json
import os
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from second_derivative.errors import DataError

SEND_REQUEST_URL = (
    "https://ndcdyn.interactivebrokers.com/AccountManagement/FlexWebService/SendRequest"
)
API_VERSION = "3"
NOT_READY = "1019"  # "Statement generation in progress. Please try again shortly."
IBKR_DOMAIN = "interactivebrokers.com"
AUDIT_FILE = Path("private") / "broker_audit.jsonl"

# (url, query params) -> response body. The CLI passes `ingest.http.get_bytes`; tests a fake.
Get = Callable[[str, Mapping[str, str]], str]
# (endpoint name, result) -> None: one audit line per call.
Audit = Callable[[str, str], None]


def append_audit(data_dir: Path, at: datetime, endpoint: str, result: str) -> None:
    """Append one line to the broker audit log (owner-only file, never rewritten)."""
    path = data_dir / AUDIT_FILE
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    line = json.dumps({"at": at.isoformat(), "endpoint": endpoint, "result": result})
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _status(body: str) -> dict[str, str] | None:
    """Return the fields of a FlexStatementResponse, or None if `body` is something else
    (the report itself)."""
    try:
        root = ET.fromstring(body)  # noqa: S314  # IBKR's reply; expat fetches no entities
    except ET.ParseError:
        raise DataError("IBKR Flex: the reply is not XML") from None
    if root.tag != "FlexStatementResponse":
        return None
    return {child.tag: (child.text or "").strip() for child in root}


def _failure(step: str, fields: Mapping[str, str], token: str) -> DataError:
    code = fields.get("ErrorCode", "?")
    message = fields.get("ErrorMessage", fields.get("Status", "")).replace(token, "***")
    return DataError(f"IBKR Flex {step} failed: error {code}: {message}")


def _statement_url(url: str) -> str:
    """Return the GetStatement address from SendRequest's reply, refused unless it is an
    https address on IBKR's own domain ending in GetStatement (the token goes nowhere else)."""
    parts = urlparse(url)
    host = parts.hostname or ""
    on_ibkr = host == IBKR_DOMAIN or host.endswith("." + IBKR_DOMAIN)
    if parts.scheme != "https" or not on_ibkr or not parts.path.endswith("GetStatement"):
        raise DataError("IBKR Flex: SendRequest named an unexpected statement address")
    return url


def fetch_report(
    token: str,
    query_id: str,
    get: Get,
    sleep: Callable[[float], None],
    audit: Audit,
    attempts: int = 12,
    wait_seconds: float = 10.0,
) -> str:
    """Return the Flex report XML for the saved query `query_id`. Waits `wait_seconds`
    between collection attempts (IBKR paces SendRequest at 10 a minute) and gives up after
    `attempts`. Raises `DataError` with IBKR's error code on any refusal."""
    fields = _status(get(SEND_REQUEST_URL, {"t": token, "q": query_id, "v": API_VERSION}))
    if fields is None or fields.get("Status") != "Success" or not fields.get("ReferenceCode"):
        audit("SendRequest", f"error {(fields or {}).get('ErrorCode', 'unreadable reply')}")
        raise _failure("SendRequest", fields or {}, token)
    audit("SendRequest", "ok")
    url = _statement_url(fields.get("Url", ""))
    params = {"t": token, "q": fields["ReferenceCode"], "v": API_VERSION}
    for attempt in range(attempts):
        if attempt:
            sleep(wait_seconds)
        body = get(url, params)
        status = _status(body)
        if status is None:
            audit("GetStatement", "ok")
            return body
        audit("GetStatement", f"error {status.get('ErrorCode', '?')}")
        if status.get("ErrorCode") != NOT_READY:
            raise _failure("GetStatement", status, token)
    raise DataError(f"IBKR Flex: report not ready after {attempts} tries; try again later")
