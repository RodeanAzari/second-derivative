"""Scheduled ingestion jobs, run records, failure email and the data-health gate (phase 2 step
5; spec/11 "Schedule", CLAUDE.md §15d, §15b "Secrets")."""

import smtplib
import ssl
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, ClassVar

import duckdb
import pandas as pd
import pytest
from pydantic import SecretStr

from second_derivative import cli
from second_derivative.alerts import email
from second_derivative.conventions.calendar import NEW_YORK
from second_derivative.errors import ConfigError
from second_derivative.ingest import jobs
from second_derivative.ingest import schedule as sch
from second_derivative.ingest.config import DatasetConfig, load_datasets
from second_derivative.ingest.jobs import DatasetResult
from second_derivative.ingest.stamping import published_at
from second_derivative.settings import Settings
from second_derivative.store.asof import write_observations
from second_derivative.store.schema import connect

T0 = datetime(2026, 11, 23, 23, 30, tzinfo=UTC)  # Monday 18:30 New York
SMTP = email.SmtpConfig("smtp.example.org", 587, "user", "s3cret-pw", "from@example.org",
                        "to@example.org")  # fmt: skip


@pytest.fixture
def con() -> Iterator[duckdb.DuckDBPyConnection]:
    c = connect(":memory:")
    yield c
    c.close()


def ds(dataset: str, frequency: str, releases: str | None = None) -> DatasetConfig:
    d: dict[str, Any] = {"source": "fred", "dataset": dataset, "frequency": frequency,
                         "lag_days": 0, "note": "t"}  # fmt: skip
    if releases:
        d["releases"] = releases
    return DatasetConfig.model_validate(d)


# ---- which job downloads what


def test_daily_job_takes_daily_releases_and_weekly_takes_everything_still_updated() -> None:
    sets = [ds("A", "daily"), ds("B", "daily", "monthly"), ds("C", "monthly"),
            ds("D", "monthly", "ended")]  # fmt: skip
    assert [d.dataset for d in sch.datasets_for("daily", sets)] == ["A"]
    assert [d.dataset for d in sch.datasets_for("weekly", sets)] == ["A", "B", "C"]


def test_the_real_config_schedules_sensibly() -> None:
    all_ = load_datasets()
    daily = {d.dataset for d in sch.datasets_for("daily", all_)}
    weekly = {d.dataset for d in sch.datasets_for("weekly", all_)}
    assert {"BAA10Y", "VIXCLS", "T10Y3M"} <= daily
    assert "CPIAUCSL" in weekly - daily
    assert "49_Industry_Portfolios_daily" in weekly - daily  # French publishes monthly
    assert not {"CP3M", "margin_debt_nyse"} & weekly  # ended: never scheduled
    assert daily <= weekly


# ---- health


def _put(con: duckdb.DuckDBPyConnection, sid: str, period: date) -> None:
    write_observations(
        con,
        pd.DataFrame(
            [
                {
                    "series_id": sid,
                    "period_date": pd.Timestamp(period),
                    "available_at": pd.Timestamp(published_at(period)),
                    "value": 1.0,
                    "vintage": pd.NaT,
                    "source": "fred",
                }
            ]
        ),
        datetime(2026, 11, 20, tzinfo=NEW_YORK),
    )


def test_health_lists_stale_and_empty_but_not_ended_series(
    con: duckdb.DuckDBPyConnection,
) -> None:
    _put(con, "fred:FRESH", date(2026, 11, 20))
    _put(con, "fred:OLD", date(2026, 10, 1))
    _put(con, "fred:GONE", date(1997, 8, 1))
    h = sch.check_health(
        con,
        [
            ds("FRESH", "daily"),
            ds("OLD", "daily"),
            ds("GONE", "monthly", "ended"),
            ds("EMPTY", "daily"),
        ],
        date(2026, 11, 23),
    )
    assert h.unhealthy == ["fred:OLD: stale (53 days)", "fred:EMPTY: no data"]
    assert h.lag_reviews == 0


def test_an_ended_dataset_never_makes_a_run_red(con: duckdb.DuckDBPyConnection) -> None:
    # Jobs never download an ended dataset, so its absence is history, not an outage.
    h = sch.check_health(con, [ds("GONE", "monthly", "ended")], date(2026, 11, 23))
    assert h.unhealthy == []


# ---- run record and status


def _record(failed: list[str] | None = None, stale: list[str] | None = None) -> sch.RunRecord:
    results = [DatasetResult("fred", "A", rows_written=3)]
    results += [DatasetResult("fred", "B", error=e) for e in failed or []]
    return sch.make_record("r1", "daily", T0, T0 + timedelta(minutes=5), "abc", results,
                           sch.Health(stale or [], 2))  # fmt: skip


def test_a_run_is_green_only_with_no_failure_and_nothing_stale() -> None:
    assert _record().status == "green"
    assert _record(failed=["DataError: x"]).status == "red"
    assert _record(stale=["fred:X: stale (9 days)"]).status == "red"
    r = _record(failed=["DataError: x"])
    assert (r.datasets, r.rows_written, r.failed) == (2, 3, ["fred:B: DataError: x"])


def test_run_records_round_trip_in_new_york_days(con: duckdb.DuckDBPyConnection) -> None:
    late = datetime(2026, 11, 24, 3, 0, tzinfo=UTC)  # 22:00 on the 23rd in New York
    rec = sch.make_record("r2", "weekly", late, late, "abc", [], sch.Health([], 0))
    sch.write_record(con, rec)
    runs = sch.read_runs(con)
    assert runs["day"].tolist() == [date(2026, 11, 23)]
    assert runs[["job", "status", "alert"]].iloc[0].tolist() == ["weekly", "green", "none"]
    with pytest.raises(duckdb.ConstraintException):
        sch.write_record(con, rec)  # append-only: a run id is written once
    with pytest.raises(ValueError, match="timezone"):
        sch.write_record(con, sch.make_record("r3", "daily", late.replace(tzinfo=None), late,
                                              "abc", [], sch.Health([], 0)))  # fmt: skip


# ---- the alert


def test_alert_text_names_failures_and_series_and_truncates() -> None:
    stale = [f"fred:S{i}: stale (9 days)" for i in range(45)]
    subject, body = sch.alert_text(_record(failed=["DataError: HTTP 500"], stale=stale), 7)
    assert subject == "daily ingest RED: 1 failed, 45 stale or empty"
    assert "fred:B: DataError: HTTP 500" in body
    assert "fred:S39: stale" in body
    assert "fred:S40" not in body
    assert "... and 5 more" in body
    assert "Publication lags to review (not failures): 7" in body
    assert "2026-11-23 18:30 EST" in body


class FakeSmtp:
    """Records the calls a real smtplib.SMTP would get."""

    instances: ClassVar[list["FakeSmtp"]] = []
    starttls_offered = True
    fail_with: Exception | None = None

    def __init__(self, host: str, port: int, **kw: Any) -> None:
        self.calls: list[tuple[str, Any]] = [("connect", (host, port, sorted(kw)))]
        self.context = kw.get("context")
        FakeSmtp.instances.append(self)

    def __enter__(self) -> "FakeSmtp":
        return self

    def __exit__(self, *a: object) -> None:
        self.calls.append(("quit", None))

    def ehlo(self) -> None:
        self.calls.append(("ehlo", None))

    def has_extn(self, name: str) -> bool:
        return name == "starttls" and self.starttls_offered

    def starttls(self, context: ssl.SSLContext) -> None:
        self.context = context
        self.calls.append(("starttls", None))

    def login(self, user: str, password: str) -> None:
        if self.fail_with:
            raise self.fail_with
        self.calls.append(("login", user))

    def send_message(self, msg: Any) -> None:
        self.calls.append(("send", msg["Subject"]))


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> type[FakeSmtp]:
    FakeSmtp.instances = []
    FakeSmtp.starttls_offered = True
    FakeSmtp.fail_with = None
    monkeypatch.setattr(smtplib, "SMTP", FakeSmtp)
    monkeypatch.setattr(smtplib, "SMTP_SSL", FakeSmtp)
    monkeypatch.setattr(email.send, "__defaults__", (FakeSmtp, FakeSmtp))
    return FakeSmtp


def test_send_requires_starttls_at_tls_1_2_before_logging_in(fake: type[FakeSmtp]) -> None:
    email.send(SMTP, email.build_message(SMTP, "s", "b"))
    calls = [c for c, _ in fake.instances[0].calls]
    assert calls == ["connect", "ehlo", "starttls", "ehlo", "login", "send", "quit"]
    ctx = fake.instances[0].context
    assert ctx is not None
    assert ctx.minimum_version == ssl.TLSVersion.TLSv1_2
    assert ctx.verify_mode == ssl.CERT_REQUIRED


def test_no_starttls_means_no_login_and_nothing_sent(fake: type[FakeSmtp]) -> None:
    fake.starttls_offered = False
    with pytest.raises(smtplib.SMTPNotSupportedError):
        email.send(SMTP, email.build_message(SMTP, "s", "b"))
    assert "login" not in [c for c, _ in fake.instances[0].calls]


def test_port_465_uses_implicit_tls(fake: type[FakeSmtp]) -> None:
    cfg = email.SmtpConfig("h", 465, "u", "p", "f@x.org", "t@x.org")
    email.send(cfg, email.build_message(cfg, "s", "b"))
    calls = [c for c, _ in fake.instances[0].calls]
    assert "starttls" not in calls
    assert fake.instances[0].calls[0][1][2] == ["context", "timeout"]


def test_notify_outcomes(fake: type[FakeSmtp]) -> None:
    assert sch.notify(_record(), 0, SMTP) == "none"
    assert fake.instances == []  # nothing sent for a green run
    assert sch.notify(_record(failed=["x"]), 0, None) == "not_configured"
    assert sch.notify(_record(failed=["x"]), 0, SMTP) == "sent"
    assert fake.instances[-1].calls[-2] == ("send", "[Second Derivative] daily ingest RED: "
                                            "1 failed, 0 stale or empty")  # fmt: skip
    fake.fail_with = smtplib.SMTPAuthenticationError(535, b"bad credentials for s3cret-pw")
    out = sch.notify(_record(failed=["x"]), 0, SMTP)
    assert out == "failed: SMTPAuthenticationError"
    assert "s3cret-pw" not in out


def test_smtp_config_all_or_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in ("SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD", "ALERT_EMAIL_FROM", "ALERT_EMAIL_TO"):
        monkeypatch.delenv(k, raising=False)
    assert email.smtp_config(Settings(_env_file=None)) is None  # type: ignore[call-arg]
    empty = {"smtp_host": "", "smtp_user": "", "smtp_password": "", "alert_email_from": "",
             "alert_email_to": ""}  # fmt: skip
    assert email.smtp_config(Settings(_env_file=None, **empty)) is None  # type: ignore[call-arg, arg-type]
    with pytest.raises(ConfigError, match="ALERT_EMAIL_TO, SMTP_PASSWORD"):
        email.smtp_config(
            Settings(_env_file=None, smtp_host="h", smtp_user="u", alert_email_from="f")  # type: ignore[call-arg]
        )
    fake_pw = "fake-test-value-123"  # not a real credential
    full = Settings(  # type: ignore[call-arg]
        _env_file=None, smtp_host="h", smtp_user="u", smtp_password=SecretStr(fake_pw),
        alert_email_from="f@x.org", alert_email_to="t@x.org",
    )  # fmt: skip
    cfg = email.smtp_config(full)
    assert cfg is not None
    assert cfg.password == fake_pw
    assert fake_pw not in repr(cfg)


# ---- the data-health gate


def _runs(days: dict[date, list[tuple[str, str]]]) -> pd.DataFrame:
    rows = [{"day": d, "job": j, "status": s, "run_id": f"{d}{j}"} for d, v in days.items()
            for j, s in v]  # fmt: skip
    return pd.DataFrame(rows, columns=["day", "job", "status", "run_id"])


def _two_green_weeks(end: date) -> dict[date, list[tuple[str, str]]]:
    out: dict[date, list[tuple[str, str]]] = {}
    for i in range(14):
        d = end - timedelta(days=i)
        if d.weekday() < 5:
            out[d] = [("daily", "green")]
        elif d.weekday() == 5:
            out[d] = [("weekly", "green")]
    return out


END = date(2026, 12, 11)  # a Friday


def test_two_full_green_weeks_pass() -> None:
    v = sch.green_verdict(_runs(_two_green_weeks(END)), END)
    assert v.green, v.reasons
    assert v.start == date(2026, 11, 28)


def test_up_to_three_missed_weekdays_are_neutral_and_a_fourth_fails() -> None:
    days = _two_green_weeks(END)
    for d in (date(2026, 11, 30), date(2026, 12, 3), date(2026, 12, 11)):  # incl. the last day
        del days[d]
    v = sch.green_verdict(_runs(days), END)
    assert v.green, v.reasons
    del days[date(2026, 12, 8)]
    v = sch.green_verdict(_runs(days), END)
    assert v.reasons == ["green daily runs on 6 of 10 weekdays; 7 needed"]


def test_each_week_needs_a_green_weekly_run_on_any_day() -> None:
    days = _two_green_weeks(END)
    del days[date(2026, 12, 5)]  # the second week's Saturday
    v = sch.green_verdict(_runs(days), END)
    assert v.reasons == ["2026-12-05 to 2026-12-11: no green weekly run"]
    days[date(2026, 12, 7)] = [("daily", "green"), ("weekly", "green")]  # caught up on Monday
    assert sch.green_verdict(_runs(days), END).green
    # A second weekly run in the first week does not stand in for the second week's.
    days.pop(date(2026, 12, 7))
    days[date(2026, 11, 30)] = [("daily", "green"), ("weekly", "green")]
    v = sch.green_verdict(_runs(days), END)
    assert v.reasons == ["2026-12-05 to 2026-12-11: no green weekly run"]


def test_the_first_week_needs_its_own_weekly_run_and_a_red_one_does_not_count() -> None:
    days = _two_green_weeks(END)
    del days[date(2026, 11, 28)]  # the first week's Saturday
    v = sch.green_verdict(_runs(days), END)
    assert v.reasons == ["2026-11-28 to 2026-12-04: no green weekly run"]
    days[date(2026, 11, 28)] = [("weekly", "red")]
    v = sch.green_verdict(_runs(days), END)
    assert v.reasons == [
        "2026-11-28: weekly run 2026-11-28weekly was red",
        "2026-11-28 to 2026-12-04: no green weekly run",
    ]


def test_any_red_run_fails_even_if_a_later_one_is_green() -> None:
    days = _two_green_weeks(END)
    days[date(2026, 12, 2)] = [("daily", "red"), ("daily", "green")]
    v = sch.green_verdict(_runs(days), END)
    assert not v.green
    assert v.reasons == ["2026-12-02: daily run 2026-12-02daily was red"]


def test_weekend_daily_runs_count_for_nothing_and_runs_outside_do_not_count() -> None:
    days = _two_green_weeks(END)
    for d in (date(2026, 11, 30), date(2026, 12, 1), date(2026, 12, 2), date(2026, 12, 3)):
        del days[d]
    days[date(2026, 12, 5)] = [("daily", "green")]  # a Saturday daily run: not the weekly
    days[date(2026, 12, 6)] = [("daily", "green")]  # a Sunday: not a weekday
    days[date(2026, 11, 27)] = [("daily", "red"), ("weekly", "green")]  # before the window
    days[date(2026, 12, 12)] = [("daily", "green")]  # after it
    v = sch.green_verdict(_runs(days), END)
    assert v.reasons == [
        "2026-12-05 to 2026-12-11: no green weekly run",
        "green daily runs on 6 of 10 weekdays; 7 needed",
    ]


# ---- the CLI end to end (downloads faked; no network in tests)


def _cli_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(Path(__file__).resolve().parents[1])  # config/ is read from the repo
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    for k in ("SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD", "ALERT_EMAIL_FROM", "ALERT_EMAIL_TO"):
        monkeypatch.setenv(k, "")


def test_cli_job_run_records_a_red_run_and_exits_1(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _cli_env(monkeypatch, tmp_path)
    seen: list[str] = []

    def fake_run(ctx: jobs.Context, datasets: list[DatasetConfig]) -> list[DatasetResult]:
        seen.extend(d.dataset for d in datasets)
        return [DatasetResult(d.source, d.dataset) for d in datasets]

    monkeypatch.setattr(jobs, "run", fake_run)
    assert cli.main(["jobs", "run", "daily"]) == 1  # empty store: every series has no data
    assert "BAA10Y" in seen
    assert "CPIAUCSL" not in seen
    out = capsys.readouterr().out  # JSON log lines share stdout with the summary
    summary = [ln for ln in out.splitlines() if ln.startswith("red: daily run ")]
    assert len(summary) == 1
    assert summary[0].endswith("alert not_configured")
    c = connect(tmp_path / "second_derivative.duckdb")
    runs = sch.read_runs(c)
    c.close()
    assert runs[["job", "status", "alert"]].iloc[0].tolist() == ["daily", "red", "not_configured"]
    assert cli.main(["jobs", "status"]) == 1
    assert "NOT GREEN" in capsys.readouterr().out


def test_cli_job_run_refuses_half_configured_email(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _cli_env(monkeypatch, tmp_path)
    monkeypatch.setenv("SMTP_HOST", "smtp.example.org")
    monkeypatch.setattr(jobs, "run", lambda *a: pytest.fail("must not download"))
    assert cli.main(["jobs", "run", "weekly"]) == 2


def test_cli_job_run_emails_when_the_store_cannot_be_opened(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake: type[FakeSmtp]
) -> None:
    _cli_env(monkeypatch, tmp_path)
    for k, v in {"SMTP_HOST": "h", "SMTP_USER": "u", "SMTP_PASSWORD": "pw",
                 "ALERT_EMAIL_FROM": "f@x.org", "ALERT_EMAIL_TO": "t@x.org"}.items():  # fmt: skip
        monkeypatch.setenv(k, v)

    def locked(path: object) -> duckdb.DuckDBPyConnection:
        raise duckdb.IOException("Could not set lock on file")

    monkeypatch.setattr("second_derivative.store.schema.connect", locked)
    assert cli.main(["jobs", "run", "daily"]) == 1
    assert fake.instances[-1].calls[-2][0] == "send"
