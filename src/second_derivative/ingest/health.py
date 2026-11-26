"""Data-health checks on stored series: history, gaps, staleness, revisions, lag vs vintages."""

from dataclasses import dataclass
from datetime import date

import duckdb
import numpy as np
import pandas as pd

from second_derivative.conventions.calendar import NEW_YORK, trading_days
from second_derivative.ingest.config import DatasetConfig, Frequency, Release
from second_derivative.store.asof import stored_rows

# Health-check age limits in calendar days, about 3x the normal release gap (daily allows for a
# long weekend), keyed by how often the source publishes (`DatasetConfig.release`). An
# indicator's own `max_staleness_days` (CLAUDE.md §6) is set separately.
HEALTH_MAX_AGE_DAYS: dict[Frequency, int] = {
    "daily": 7, "weekly": 21, "monthly": 93, "quarterly": 276, "annual": 730
}  # fmt: skip


@dataclass(frozen=True)
class SeriesHealth:
    """Health of one stored series as of `checked_on`."""

    series_id: str
    frequency: Frequency
    lag_days: int
    periods: int
    rows: int
    first_period: date | None
    last_period: date | None
    age_days: int | None  # from first publication of the newest period
    revised_periods: int  # periods stored more than once
    vintage_periods: int  # periods whose first publication is a real vintage date
    lag_periods: int  # periods whose first publication comes from the lag
    delay_median_days: float | None  # first-release delay seen in real vintages
    delay_p90_days: float | None
    missing_periods: int  # expected by the frequency (NYSE days for daily) but absent
    extra_periods: int  # daily only: dates that are not NYSE trading days
    largest_gap_days: int | None
    release: Release  # how often the source publishes; "ended" = no longer updated

    @property
    def problems(self) -> list[str]:
        """Return the failed checks, empty when healthy. An ended series is never stale."""
        if self.periods == 0 or self.age_days is None:
            return ["no data"]
        found: list[str] = []
        if self.release != "ended" and self.age_days > HEALTH_MAX_AGE_DAYS[self.release]:
            found.append(f"stale ({self.age_days} days)")
        if self.delay_p90_days is not None and self.lag_days < self.delay_p90_days:
            found.append(
                f"lag {self.lag_days}d below observed first-release delay "
                f"(p90 {self.delay_p90_days:.0f}d)"
            )
        return found


def _missing_and_extra(
    periods: pd.DatetimeIndex, frequency: Frequency, calendar: str = "nyse"
) -> tuple[int, int]:
    if len(periods) < 2:
        return 0, 0
    if frequency == "daily" and calendar == "every_day":
        expected = pd.date_range(periods[0], periods[-1], freq="D")
        return int((~expected.isin(periods)).sum()), 0
    if frequency == "daily":
        expected = pd.DatetimeIndex(trading_days(periods[0].date(), periods[-1].date()))
        missing = int((~expected.isin(periods)).sum())
        extra = int((~periods.isin(expected)).sum())
        return missing, extra
    if frequency == "weekly":
        steps = np.diff(periods.to_numpy()).astype("timedelta64[D]").astype(int)
        return int(np.maximum(np.round(steps / 7) - 1, 0).sum()), 0
    step = {"quarterly": 3, "annual": 12}.get(frequency, 1)
    months = periods.year * 12 + periods.month
    return int(np.maximum(np.diff(months.to_numpy()) // step - 1, 0).sum()), 0


def check_series(
    con: duckdb.DuckDBPyConnection, series_id: str, cfg: DatasetConfig, checked_on: date
) -> SeriesHealth:
    """Return the health of one series from all its stored rows."""
    rows = stored_rows(con, series_id)
    if rows.empty:
        return SeriesHealth(
            series_id, cfg.frequency, cfg.lag_days, 0, 0, None, None, None,
            0, 0, 0, None, None, 0, 0, None, cfg.release,
        )  # fmt: skip
    # drop_duplicates, not groupby().first(): the latter skips NaN per column (vintage).
    firsts = rows.drop_duplicates("period_date", keep="first").set_index("period_date")
    periods = pd.DatetimeIndex(firsts.index)
    newest_first_pub = firsts["available_at"].iloc[-1].astimezone(NEW_YORK).date()
    has_vintage = firsts["vintage"].notna()
    delays = (firsts.loc[has_vintage, "vintage"] - periods[has_vintage.to_numpy()]).dt.days
    missing, extra = _missing_and_extra(periods, cfg.frequency, cfg.calendar)
    gaps = np.diff(periods.to_numpy()).astype("timedelta64[D]").astype(int)
    return SeriesHealth(
        series_id=series_id,
        frequency=cfg.frequency,
        lag_days=cfg.lag_days,
        periods=len(periods),
        rows=len(rows),
        first_period=periods[0].date(),
        last_period=periods[-1].date(),
        age_days=(checked_on - newest_first_pub).days,
        revised_periods=int((rows.groupby("period_date").size() > 1).sum()),
        vintage_periods=int(has_vintage.sum()),
        lag_periods=int((~has_vintage).sum()),
        delay_median_days=float(delays.median()) if len(delays) else None,
        delay_p90_days=float(delays.quantile(0.9)) if len(delays) else None,
        missing_periods=missing,
        extra_periods=extra,
        largest_gap_days=int(gaps.max()) if len(gaps) else None,
        release=cfg.release,
    )


def series_ids(con: duckdb.DuckDBPyConnection, cfg: DatasetConfig) -> list[str]:
    """Return the stored series ids that belong to a dataset (several for prices and French)."""
    base = f"{cfg.source}:{cfg.dataset}"
    found = con.execute(
        """
        SELECT DISTINCT series_id FROM observations
        WHERE series_id = ? OR starts_with(series_id, ?) ORDER BY series_id
        """,
        [base, base + ":"],
    ).fetchall()
    return [str(row[0]) for row in found] or [base]
