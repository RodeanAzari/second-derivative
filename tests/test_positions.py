"""The owner's positions: Flex import, the encrypted vault (phase 3c-ii step 1) and the
Flex Web Service fetch (step 2, tests at the end).

What must hold (spec/09c, CLAUDE.md §2 rule 11, §15b): the report is read as the broker wrote
it (summary rows only, totals skipped, the latest net asset value); a malformed report fails
loudly and names the row; account ids are never stored; snapshots are unreadable without the
key and cannot be silently replaced; deletion leaves nothing; no log line carries a holding,
an amount or an account id; and the package has no way to place an order or move money.
Every account here is made up.
"""

import ast
import json
import os
import re
import stat
from collections.abc import Mapping
from datetime import date, datetime
from pathlib import Path

import pytest

from second_derivative import cli
from second_derivative.errors import ConfigError, DataError
from second_derivative.ingest import http
from second_derivative.positions import flex, flex_web, gateway, vault
from second_derivative.positions.model import AccountMargin, MarginReading, Snapshot

SECRET = vault.new_key()


def key(raw: str) -> str:
    return vault.account_key(SECRET, raw)


def report(
    to_date: str = "20261208",
    second_to_date: str = "20261208",
    mark: str = 'markPrice="31.5"',
    when: str = "20261209;101500",
) -> str:
    return f"""<FlexQueryResponse queryName="sd" type="AF">
<FlexStatements count="2">
<FlexStatement accountId="U9990001" fromDate="{to_date}" toDate="{to_date}" whenGenerated="{when}">
  <AccountInformation accountId="U9990001" currency="CAD" accountType="Individual" />
  <EquitySummaryInBase>
    <EquitySummaryByReportDateInBase accountId="U9990001" reportDate="20261205" total="90000" />
    <EquitySummaryByReportDateInBase accountId="U9990001" reportDate="20261208" total="100000.5" />
  </EquitySummaryInBase>
  <CashReport>
    <CashReportCurrency accountId="U9990001" currency="BASE_SUMMARY" endingCash="-5000" />
    <CashReportCurrency accountId="U9990001" currency="USD" endingCash="-3650" />
  </CashReport>
  <OpenPositions>
    <OpenPosition accountId="U9990001" symbol="XYZQ" assetCategory="STK" subCategory="ETF"
      listingExchange="ARCA" currency="USD" position="100" multiplier="1" {mark}
      positionValue="3150" fxRateToBase="1.37" levelOfDetail="SUMMARY" />
    <OpenPosition accountId="U9990001" symbol="XYZQ" assetCategory="STK" subCategory="ETF"
      currency="USD" position="40" multiplier="1" markPrice="31.5" positionValue="1260"
      fxRateToBase="1.37" levelOfDetail="LOT" />
    <OpenPosition accountId="U9990001" symbol="XYZQ  270115P00030000" assetCategory="OPT"
      currency="USD" position="-2" multiplier="100" markPrice="1.25" positionValue="-250"
      fxRateToBase="1.37" underlyingSymbol="XYZQ" strike="30" expiry="2027-01-15" putCall="P"
      levelOfDetail="SUMMARY" />
  </OpenPositions>
</FlexStatement>
<FlexStatement accountId="U9990002" fromDate="{second_to_date}" toDate="{second_to_date}"
  whenGenerated="20261209;101501">
  <AccountInformation accountId="U9990002" currency="CAD" accountType="TFSA" />
  <OpenPositions>
    <OpenPosition accountId="U9990002" symbol="ABCD" assetCategory="STK" listingExchange="TSE"
      currency="CAD" position="1,000" markPrice="12" positionValue="12000" fxRateToBase="1" />
  </OpenPositions>
</FlexStatement>
</FlexStatements>
</FlexQueryResponse>"""


def test_parse_reads_positions_cash_and_net_liquidation_as_the_broker_wrote_them() -> None:
    snap = flex.parse(report(), key)
    assert snap.report_date == date(2026, 12, 8)
    assert snap.generated_at == datetime(2026, 12, 9, 10, 15, 1)  # the later statement
    a1, a2 = snap.accounts
    assert (a1.account_key, a1.base_currency, a1.account_type) == (key("U9990001"), "CAD",
                                                                    "Individual")  # fmt: skip
    assert a1.net_liquidation == pytest.approx(100000.5)  # latest reportDate, not the first row
    assert a2.net_liquidation is None
    assert a2.account_type == "TFSA"
    assert a1.maintenance_requirement is None  # not in a Flex report: step 2
    # Lot rows skipped (they repeat the summary); 3 summary positions remain.
    assert [p.symbol for p in snap.positions] == ["XYZQ", "XYZQ  270115P00030000", "ABCD"]
    etf, opt, tsx = snap.positions
    assert (etf.sub_category, etf.quantity, etf.fx_to_base) == ("ETF", 100.0, 1.37)
    assert (opt.quantity, opt.multiplier, opt.strike, opt.expiry, opt.put_call) == (
        -2.0, 100.0, 30.0, date(2027, 1, 15), "P")  # fmt: skip
    assert opt.underlying_symbol == "XYZQ"
    assert tsx.quantity == 1000.0
    assert tsx.multiplier == 1.0
    assert tsx.strike is None
    assert tsx.expiry is None
    # BASE_SUMMARY is a total, not a currency.
    assert [(c.currency, c.amount) for c in snap.cash] == [("USD", -3650.0)]


def test_account_ids_are_never_stored() -> None:
    snap = flex.parse(report(), key)
    text = repr(snap.to_json())
    assert "U9990001" not in text
    assert "U9990002" not in text
    assert key("U9990001") != key("U9990002")
    assert vault.account_key(vault.new_key(), "U9990001") != key("U9990001")  # keyed
    assert re.fullmatch(r"[0-9a-f]{12}", key("U9990001"))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"mark": ""}, "position row 1 has no markPrice"),
        ({"mark": 'markPrice="n/a"'}, "non-numeric markPrice"),
        ({"second_to_date": "20261205"}, "different dates"),
        ({"when": "yesterday"}, "unreadable"),
    ],
)
def test_bad_reports_fail_loudly_and_name_the_problem(kwargs: dict[str, str], message: str) -> None:
    with pytest.raises(DataError, match=message):
        flex.parse(report(**kwargs), key)


def test_wrong_files_are_rejected() -> None:
    with pytest.raises(DataError, match="not valid XML"):
        flex.parse("account,symbol\nU1,XYZ", key)
    with pytest.raises(DataError, match="root element"):
        flex.parse("<Statement/>", key)
    with pytest.raises(DataError, match="no FlexStatement"):
        flex.parse("<FlexQueryResponse><FlexStatements/></FlexQueryResponse>", key)
    no_base = report().replace('currency="CAD" accountType="Individual" ', "")
    with pytest.raises(DataError, match="no base currency"):
        flex.parse(no_base, key)


def test_dashed_dates_read_the_same_as_compact_ones() -> None:
    dashed = report(to_date="2026-12-08", second_to_date="2026-12-08",
                    when="2026-12-09;10:15:00")  # fmt: skip
    assert flex.parse(dashed, key).report_date == date(2026, 12, 8)


def test_vault_round_trip_is_encrypted_private_and_idempotent(tmp_path: Path) -> None:
    snap = flex.parse(report(), key)
    path, new = vault.save(snap, tmp_path, SECRET)
    assert new
    assert path.parent == tmp_path / "private" / "positions"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    raw = path.read_bytes()
    assert b"XYZQ" not in raw
    assert b"100000" not in raw
    assert vault.load(path, SECRET) == snap
    assert vault.latest(tmp_path, SECRET) == snap
    assert vault.save(snap, tmp_path, SECRET) == (path, False)  # same report: nothing written


def test_a_stored_snapshot_is_never_replaced(tmp_path: Path) -> None:
    snap = flex.parse(report(), key)
    vault.save(snap, tmp_path, SECRET)
    changed = Snapshot(snap.report_date, snap.generated_at, snap.accounts, snap.positions[:1],
                       snap.cash)  # fmt: skip
    with pytest.raises(DataError, match="already stored"):
        vault.save(changed, tmp_path, SECRET)


def test_wrong_key_or_altered_file_cannot_be_read(tmp_path: Path) -> None:
    path, _ = vault.save(flex.parse(report(), key), tmp_path, SECRET)
    with pytest.raises(ConfigError, match="cannot decrypt"):
        vault.load(path, vault.new_key())
    data = bytearray(path.read_bytes())
    data[60] ^= 1
    path.write_bytes(bytes(data))
    with pytest.raises(ConfigError, match="cannot decrypt"):
        vault.load(path, SECRET)
    with pytest.raises(ConfigError, match="not a valid key"):
        vault.load(path, "not-a-key")


def test_delete_all_leaves_nothing(tmp_path: Path) -> None:
    vault.save(flex.parse(report(), key), tmp_path, SECRET)
    vault.save(flex.parse(report(when="20261210;090000"), key), tmp_path, SECRET)
    assert len(vault.snapshots(tmp_path)) == 2
    assert vault.delete_all(tmp_path) == 2
    assert not vault.folder(tmp_path).exists()
    assert vault.delete_all(tmp_path) == 0
    with pytest.raises(DataError, match="no positions stored"):
        vault.latest(tmp_path, SECRET)


def test_cli_import_logs_counts_only_and_show_prints_the_holdings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("POSITIONS_KEY", raising=False)
    assert cli.main(["positions", "init-key"]) == 0
    env_text = (tmp_path / ".env").read_text()
    assert stat.S_IMODE((tmp_path / ".env").stat().st_mode) == 0o600
    secret = env_text.split("POSITIONS_KEY=", 1)[1].strip()
    out = capsys.readouterr().out
    assert secret not in out  # the key is never printed
    assert cli.main(["positions", "init-key"]) == 1  # never overwritten
    capsys.readouterr()

    flex_file = tmp_path / "report.xml"
    flex_file.write_text(report())
    assert cli.main(["positions", "import", str(flex_file)]) == 0
    imported = capsys.readouterr().out
    assert cli.main(["positions", "show"]) == 0
    shown = capsys.readouterr().out
    assert "XYZQ" in shown
    assert "TFSA" in shown
    log_lines = [ln for ln in (imported + shown).splitlines() if ln.startswith("{")]
    assert log_lines  # the import was logged
    for ln in log_lines:
        for private in ("U9990001", "XYZQ", "ABCD", "3150", "100000", secret):
            assert private not in ln
    assert "U9990001" not in shown  # the screen shows the stand-in, not the account id

    assert cli.main(["positions", "delete"]) == 2  # needs --yes
    assert cli.main(["positions", "delete", "--yes"]) == 0
    assert not vault.folder(tmp_path / "data").exists()


FORBIDDEN = re.compile(r"order|trade|transfer|withdraw|deposit|cancel|modify|submit|place|wire",
                       re.IGNORECASE)  # fmt: skip


def test_positions_package_has_no_order_or_money_movement_code() -> None:
    """CLAUDE.md §2 rule 11: the broker code has no order, transfer or instruction method."""
    package = Path(flex.__file__).parent
    names = []
    for src in package.glob("*.py"):
        tree = ast.parse(src.read_text())
        defs = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        names += [n.name for n in ast.walk(tree) if isinstance(n, defs)]
    assert names  # the scan saw the code
    assert [n for n in names if FORBIDDEN.search(n)] == []


def test_the_forbidden_name_scan_catches_an_order_method() -> None:
    """Positive control for the scan above."""
    assert FORBIDDEN.search("place_order")
    assert FORBIDDEN.search("submitTrade")
    assert not FORBIDDEN.search("snapshot")


def test_init_key_keeps_other_settings_and_makes_an_existing_env_private(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    env = tmp_path / ".env"
    env.write_text("FRED_API_KEY=abc\nPOSITIONS_KEY=\n")
    os.chmod(env, 0o644)
    assert cli.main(["positions", "init-key"]) == 0
    lines = env.read_text().splitlines()
    assert lines[0] == "FRED_API_KEY=abc"  # other settings kept
    assert sum(ln.startswith("POSITIONS_KEY=") for ln in lines) == 1
    assert stat.S_IMODE(env.stat().st_mode) == 0o600


# Flex Web Service fetch (step 2).
# What must hold (spec/09c, CLAUDE.md §2 rule 11, §15b), from IBKR's documented two-call
# protocol: SendRequest is asked once with the token, query id and version 3; the report is
# collected from the address it names with the reference code, waiting while IBKR answers 1019
# (still generating) and giving up after the set number of tries; any other refusal fails
# loudly with IBKR's code; the token is sent only to IBKR's own https addresses, never logged,
# never in the audit log and never in an error; every call leaves one audit line; and the
# package names no endpoint but the two read-only ones. Responses here are made up.

TOKEN = "123456789012345678901234"  # noqa: S105  # made up
QUERY = "987654"
REF = "5551234567"
STATEMENT_URL = (
    "https://ndcdyn.interactivebrokers.com/AccountManagement/FlexWebService/GetStatement"
)


def sent(url: str = STATEMENT_URL, ref: str = REF) -> str:
    return f"""<FlexStatementResponse timestamp='16 December, 2026 10:00 AM EST'>
<Status>Success</Status><ReferenceCode>{ref}</ReferenceCode><Url>{url}</Url>
</FlexStatementResponse>"""


def refused(code: str, message: str, status: str = "Fail") -> str:
    return f"""<FlexStatementResponse timestamp='16 December, 2026 10:00 AM EST'>
<Status>{status}</Status><ErrorCode>{code}</ErrorCode><ErrorMessage>{message}</ErrorMessage>
</FlexStatementResponse>"""


NOT_READY = refused("1019", "Statement generation in progress. Please try again shortly.", "Warn")


class Broker:
    """Answers each GET from a script and records what was asked."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = replies
        self.calls: list[tuple[str, dict[str, str]]] = []

    def get(self, url: str, params: Mapping[str, str]) -> str:
        self.calls.append((url, dict(params)))
        return self.replies.pop(0)


def run(replies: list[str], attempts: int = 12) -> tuple[str, Broker, list[float], list[str]]:
    broker = Broker(replies)
    waits: list[float] = []
    audit: list[str] = []
    xml = flex_web.fetch_report(
        TOKEN, QUERY, broker.get, waits.append,
        lambda endpoint, result: audit.append(f"{endpoint} {result}"), attempts=attempts,
    )  # fmt: skip
    return xml, broker, waits, audit


def test_report_is_requested_then_collected_after_waiting_while_it_is_generated() -> None:
    xml, broker, waits, audit = run([sent(), NOT_READY, NOT_READY, report()])
    assert xml == report()
    assert broker.calls[0] == (flex_web.SEND_REQUEST_URL, {"t": TOKEN, "q": QUERY, "v": "3"})
    assert broker.calls[1:] == [(STATEMENT_URL, {"t": TOKEN, "q": REF, "v": "3"})] * 3
    assert waits == [10.0, 10.0]  # no wait before the first collection, one per retry
    assert audit == ["SendRequest ok", "GetStatement error 1019", "GetStatement error 1019",
                     "GetStatement ok"]  # fmt: skip
    assert flex.parse(xml, lambda raw: raw).accounts  # the same parser reads it


def test_the_older_servlet_address_is_accepted_when_ibkr_names_it() -> None:
    old = (
        "https://gdcdyn.interactivebrokers.com/Universal/servlet/FlexStatementService.GetStatement"
    )
    _, broker, _, _ = run([sent(url=old), report()])
    assert broker.calls[1][0] == old


def test_a_refused_request_fails_with_ibkrs_code_and_never_tries_to_collect() -> None:
    with pytest.raises(DataError, match=r"SendRequest failed: error 1012: Token has expired"):
        run([refused("1012", "Token has expired.")])
    broker = Broker([refused("1003", f"Statement is not available for {TOKEN}")])
    with pytest.raises(DataError) as exc:
        flex_web.fetch_report(TOKEN, QUERY, broker.get, lambda s: None, lambda e, r: None)
    assert TOKEN not in str(exc.value)  # scrubbed even if IBKR repeats it
    assert len(broker.calls) == 1


def test_a_refusal_while_collecting_fails_at_once() -> None:
    with pytest.raises(DataError, match=r"GetStatement failed: error 1020"):
        run([sent(), NOT_READY, refused("1020", "Invalid request or unable to validate request.")])


def test_it_gives_up_after_the_set_number_of_tries() -> None:
    broker = Broker([sent()] + [NOT_READY] * 3)
    waits: list[float] = []
    with pytest.raises(DataError, match="not ready after 3 tries"):
        flex_web.fetch_report(TOKEN, QUERY, broker.get, waits.append, lambda e, r: None,
                              attempts=3)  # fmt: skip
    assert len(broker.calls) == 4
    assert waits == [10.0, 10.0]


@pytest.mark.parametrize(
    "url",
    [
        "http://ndcdyn.interactivebrokers.com/AccountManagement/FlexWebService/GetStatement",
        "https://interactivebrokers.com.example.net/FlexWebService/GetStatement",
        "https://evil-interactivebrokers.com/FlexWebService/GetStatement",
        "https://ndcdyn.interactivebrokers.com/AccountManagement/FlexWebService/SendRequest",
        "",
    ],
)
def test_the_token_goes_only_to_ibkrs_own_statement_address(url: str) -> None:
    broker = Broker([sent(url=url), report()])
    with pytest.raises(DataError, match="unexpected statement address"):
        flex_web.fetch_report(TOKEN, QUERY, broker.get, lambda s: None, lambda e, r: None)
    assert len(broker.calls) == 1  # nothing was sent there


@pytest.mark.parametrize("reply", ["<html>Service unavailable</html>", "not xml at all"])
def test_an_unexpected_reply_fails_loudly(reply: str) -> None:
    with pytest.raises(DataError):
        run([reply])


def test_the_audit_log_appends_one_private_line_per_call_with_no_payload(tmp_path: Path) -> None:
    at = datetime(2026, 12, 16, 10, 0)
    flex_web.append_audit(tmp_path, at, "SendRequest", "ok")
    flex_web.append_audit(tmp_path, at, "GetStatement", "error 1019")
    path = tmp_path / flex_web.AUDIT_FILE
    rows = [json.loads(ln) for ln in path.read_text().splitlines()]
    assert rows == [
        {"at": "2026-12-16T10:00:00", "endpoint": "SendRequest", "result": "ok"},
        {"at": "2026-12-16T10:00:00", "endpoint": "GetStatement", "result": "error 1019"},
    ]
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


TRADING = re.compile(r"iserver|order|trade|transfer|withdraw|deposit|cancel|modify|submit|wire",
                     re.IGNORECASE)  # fmt: skip


def _string_constants(src: Path) -> list[str]:
    """Every string literal in `src` except docstrings and other bare-expression strings."""
    tree = ast.parse(src.read_text())
    prose = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr)}
    return [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)
            and isinstance(n.value, str) and id(n) not in prose]  # fmt: skip


def test_the_package_names_no_broker_endpoint_but_the_read_only_ones() -> None:
    """CLAUDE.md §2 rule 11: no order, transfer or instruction endpoint is reachable."""
    package = Path(flex_web.__file__).parent
    code = [s for src in package.glob("*.py") for s in _string_constants(src)]
    assert [s for s in code if TRADING.search(s)] == []
    endpoints = {
        s for s in code if "://" in s or s.startswith(("portfolio", "iserver", "/v1", "/api"))
    }
    assert endpoints == {flex_web.SEND_REQUEST_URL, gateway.ACCOUNTS_PATH, gateway.SUMMARY_PATH}


def test_the_endpoint_scan_catches_a_trading_path(tmp_path: Path) -> None:
    """Positive control: a trading path in code is seen; the same words in a docstring are not."""
    src = tmp_path / "x.py"
    src.write_text(
        '"""Never calls iserver/account/{}/orders."""\nPATH = "iserver/account/{}/orders"\n'
    )
    assert _string_constants(src) == ["iserver/account/{}/orders"]
    assert TRADING.search("iserver/account/{}/orders")
    assert not TRADING.search(gateway.SUMMARY_PATH)


def test_cli_fetch_stores_the_report_and_logs_neither_token_nor_holdings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    secret = vault.new_key()
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("POSITIONS_KEY", secret)
    monkeypatch.delenv("IBKR_FLEX_TOKEN", raising=False)
    monkeypatch.delenv("IBKR_FLEX_QUERY_ID", raising=False)
    assert cli.main(["positions", "fetch"]) == 1
    assert "IBKR_FLEX_TOKEN" in capsys.readouterr().out

    monkeypatch.setenv("IBKR_FLEX_TOKEN", TOKEN)
    monkeypatch.setenv("IBKR_FLEX_QUERY_ID", QUERY)
    broker = Broker([sent(), report()])
    monkeypatch.setattr(http, "get_bytes",
                        lambda session, url, params: broker.get(url, params).encode())  # fmt: skip
    assert cli.main(["positions", "fetch"]) == 0
    out = capsys.readouterr().out
    assert "stored: report of 2026-12-08" in out
    assert len(vault.snapshots(tmp_path / "data")) == 1
    audit = (tmp_path / "data" / flex_web.AUDIT_FILE).read_text()
    assert audit.count("\n") == 2
    for text in (out, audit):
        for private in (TOKEN, "U9990001", REF):
            assert private not in text
    for ln in (ln for ln in out.splitlines() if ln.startswith("{")):
        for private in ("XYZQ", "ABCD", "3150", "100000"):
            assert private not in ln


# Margin from the Client Portal Gateway (step 2). What must hold: the accounts list is read
# before any summary; each account's net liquidation, maintenance requirement and excess
# liquidity are taken as reported (`amount`; None where `isNull` or absent); account ids never
# reach a reading, an error, the audit log or a log line; only https on a loopback address is
# accepted (the certificate is not checked); each call leaves one audit line; readings are
# encrypted, never replaced, and removed by delete. Ids and figures here are made up.

GATEWAY = "https://localhost:5000/v1/api"


def money(amount: float | None, currency: str = "CAD", is_null: bool = False) -> dict[str, object]:
    return {"amount": amount, "currency": currency, "isNull": is_null, "timestamp": 1797436800000}


def summary(nlv: float = 100000.0, maint: float | None = 25000.0, excess: float = 75000.0,
            currency: str = "CAD") -> str:  # fmt: skip
    return json.dumps({
        "accountcode": {"amount": 0.0, "currency": None, "isNull": False, "value": "U9990001"},
        "netliquidation": money(nlv, currency),
        "maintmarginreq": money(0.0 if maint is None else maint, currency, is_null=maint is None),
        "excessliquidity": money(excess, currency),
        "maintmarginreq-c": money(1.0, currency),
    })  # fmt: skip


class Gateway:
    def __init__(self, replies: dict[str, str]) -> None:
        self.replies = replies
        self.calls: list[str] = []

    def get(self, url: str) -> str:
        self.calls.append(url)
        reply = self.replies[url]
        if reply.startswith("HTTP"):
            raise DataError(f"download failed: {url}: {reply}")
        return reply


ACCOUNTS = json.dumps([{"id": "U9990001", "accountId": "U9990001", "currency": "CAD"},
                       {"id": "U9990002", "accountId": "U9990002", "currency": "CAD"}])  # fmt: skip
READ_AT = datetime(2026, 12, 16, 20, 0)


def read(replies: dict[str, str], url: str = GATEWAY) -> tuple[object, Gateway, list[str]]:
    gw, audit = Gateway(replies), []
    reading = gateway.read_margin(url, gw.get, lambda e, r: audit.append(f"{e} {r}"), key,
                                  READ_AT)  # fmt: skip
    return reading, gw, audit


def test_margin_is_read_per_account_as_reported_after_the_accounts_list() -> None:
    reading, gw, audit = read({
        f"{GATEWAY}/portfolio/accounts": ACCOUNTS,
        f"{GATEWAY}/portfolio/U9990001/summary": summary(),
        f"{GATEWAY}/portfolio/U9990002/summary": summary(50000.0, None, 50000.0),
    })  # fmt: skip
    assert gw.calls == [f"{GATEWAY}/portfolio/accounts", f"{GATEWAY}/portfolio/U9990001/summary",
                        f"{GATEWAY}/portfolio/U9990002/summary"]  # fmt: skip
    assert reading == MarginReading(READ_AT, (
        AccountMargin(key("U9990001"), "CAD", 100000.0, 25000.0, 75000.0),
        AccountMargin(key("U9990002"), "CAD", 50000.0, None, 50000.0),  # isNull, amount 0 -> None
    ))  # fmt: skip
    assert "U9990001" not in json.dumps(reading.to_json())
    assert audit == ["portfolio/accounts ok", "portfolio/{}/summary ok", "portfolio/{}/summary ok"]


def test_a_trailing_slash_in_the_gateway_url_is_harmless() -> None:
    replies = {f"{GATEWAY}/portfolio/accounts": json.dumps([{"accountId": "U9990001"}]),
               f"{GATEWAY}/portfolio/U9990001/summary": summary()}  # fmt: skip
    _, gw, _ = read(replies, url=GATEWAY + "/")
    assert gw.calls[0] == f"{GATEWAY}/portfolio/accounts"


@pytest.mark.parametrize(
    "url",
    ["http://localhost:5000/v1/api", "https://example.com:5000/v1/api",
     "https://localhost.example.com/v1/api", "https://192.168.1.20:5000/v1/api", ""],
)  # fmt: skip
def test_only_a_loopback_https_gateway_is_accepted(url: str) -> None:
    gw = Gateway({})
    with pytest.raises(DataError, match="IBKR_GATEWAY_URL"):
        gateway.read_margin(url, gw.get, lambda e, r: None, key, READ_AT)
    assert gw.calls == []


def test_a_failed_summary_names_the_account_by_its_stand_in_and_is_audited() -> None:
    gw, audit = Gateway({f"{GATEWAY}/portfolio/accounts": ACCOUNTS,
                         f"{GATEWAY}/portfolio/U9990001/summary": "HTTP 401"}), []  # fmt: skip
    with pytest.raises(DataError) as exc:
        gateway.read_margin(GATEWAY, gw.get, lambda e, r: audit.append(f"{e} {r}"), key, READ_AT)
    assert "U9990001" not in str(exc.value)
    assert key("U9990001") in str(exc.value)
    assert audit == ["portfolio/accounts ok", "portfolio/{}/summary error"]


@pytest.mark.parametrize(
    ("accounts", "summary_text", "message"),
    [
        ("[]", "", "no accounts"),
        ("<html>login</html>", "", "not JSON"),
        (json.dumps([{"currency": "CAD"}]), "", "no accountId"),
        (ACCOUNTS[:1] + json.dumps({"accountId": "U9990001"}) + "]", "[1, 2]", "not an object"),
        (json.dumps([{"accountId": "U9990001"}]),
         json.dumps({"maintmarginreq": {"amount": "lots", "currency": "CAD"}}), "not a number"),
        (json.dumps([{"accountId": "U9990001"}]),
         json.dumps({"maintmarginreq": {"amount": True, "currency": "CAD"}}), "not a number"),
        (json.dumps([{"accountId": "U9990001"}]),
         json.dumps({"maintmarginreq": money(1.0, "CAD"), "netliquidation": money(1.0, "USD")}),
         "currency"),
    ],
)  # fmt: skip
def test_unexpected_gateway_replies_fail_loudly(accounts: str, summary_text: str,
                                                message: str) -> None:  # fmt: skip
    replies = {f"{GATEWAY}/portfolio/accounts": accounts,
               f"{GATEWAY}/portfolio/U9990001/summary": summary_text}  # fmt: skip
    with pytest.raises(DataError, match=message):
        read(replies)


def test_margin_readings_are_encrypted_never_replaced_and_deleted(tmp_path: Path) -> None:
    reading = MarginReading(READ_AT, (AccountMargin(key("U9990001"), "CAD", 1.0, 2.0, 3.0),))
    assert vault.latest_margin(tmp_path, SECRET) is None
    path = vault.save_margin(reading, tmp_path, SECRET)
    # With its quotes: base64 ciphertext holds the bare letters by chance now and then.
    assert b'"CAD"' not in path.read_bytes()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert vault.latest_margin(tmp_path, SECRET) == reading
    with pytest.raises(DataError, match="already stored"):
        vault.save_margin(reading, tmp_path, SECRET)
    later = MarginReading(datetime(2026, 12, 17, 20, 0), reading.accounts)
    vault.save_margin(later, tmp_path, SECRET)
    assert vault.latest_margin(tmp_path, SECRET) == later
    with pytest.raises(ConfigError):
        vault.latest_margin(tmp_path, vault.new_key())
    assert vault.snapshots(tmp_path) == []  # readings are not mistaken for snapshots
    assert vault.delete_all(tmp_path) == 2
    assert not vault.folder(tmp_path).exists()


def test_cli_margin_stores_a_reading_and_show_prints_it_beside_the_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    secret = vault.new_key()
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("POSITIONS_KEY", secret)
    monkeypatch.delenv("IBKR_GATEWAY_URL", raising=False)
    (tmp_path / "report.xml").write_text(report())
    assert cli.main(["positions", "import", str(tmp_path / "report.xml")]) == 0
    base = f"{GATEWAY}/portfolio"
    gw = Gateway({f"{base}/accounts": ACCOUNTS,
                  f"{base}/U9990001/summary": summary(110000.55, 25000.0, 85000.0),
                  f"{base}/U9990002/summary": summary(12000.0, 0.0, 12000.0)})  # fmt: skip
    sessions = []

    def fake_get_bytes(session: object, url: str, params: object = None) -> bytes:
        sessions.append(session)
        return gw.get(url).encode()

    monkeypatch.setattr(http, "get_bytes", fake_get_bytes)
    capsys.readouterr()
    assert cli.main(["positions", "margin"]) == 0
    assert all(s.verify is False for s in sessions)  # type: ignore[attr-defined]  # requests.Session
    assert cli.main(["positions", "show"]) == 0
    out = capsys.readouterr().out
    assert (
        "maintenance 25,000, excess liquidity 85,000, net liquidation 110,001 CAD "
        "(+10.0% vs the snapshot)" in out
    )
    for ln in (ln for ln in out.splitlines() if ln.startswith("{")):
        for private in ("U9990001", "25000", "85000", "110000"):
            assert private not in ln
    assert "U9990001" not in out
    audit = (tmp_path / "data" / flex_web.AUDIT_FILE).read_text()
    assert audit.count("\n") == 3
    assert "U9990001" not in audit
