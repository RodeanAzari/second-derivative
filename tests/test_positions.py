"""The owner's positions: Flex import and the encrypted vault (phase 3c-ii step 1).

What must hold (spec/09c, CLAUDE.md §2 rule 11, §15b): the report is read as the broker wrote
it (summary rows only, totals skipped, the latest net asset value); a malformed report fails
loudly and names the row; account ids are never stored; snapshots are unreadable without the
key and cannot be silently replaced; deletion leaves nothing; no log line carries a holding,
an amount or an account id; and the package has no way to place an order or move money.
Every account here is made up.
"""

import ast
import os
import re
import stat
from datetime import date, datetime
from pathlib import Path

import pytest

from second_derivative import cli
from second_derivative.errors import ConfigError, DataError
from second_derivative.positions import flex, vault
from second_derivative.positions.model import Snapshot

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
