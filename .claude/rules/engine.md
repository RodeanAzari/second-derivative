---
paths:
  - "src/**"
  - "config/**"
  - "tests/**"
---
# Rules for engine code, config and tests
Full text: §4-§6 in `docs/architecture.md`, §15 in `docs/standards.md`.

**Store and conventions (§5)**
- Read only through `asof(series_id, as_of)`. Stored rows never change; a different value for
  the same key is an error. Naive UTC in the store, America/New_York out of `asof()`.
- "Weekly" = last NYSE trading day of the week; "as of D" = available by 18:00 ET on D.
- Market labels and indicators: price return. Sector labels, Relative Risk, portfolios: total
  return. Never mix the two in one calculation.
- Staleness: carry forward up to `max_staleness_days`, then drop and reweight. `coverage` < 70%
  shows "reduced inputs", < 50% is not published.
- Re-estimated series (NFCI, EBP, CFNAI, GSCPI, PCA indices): `lookahead_risk: true`, grade
  capped at B, gate reports with and without them.
- SEC filings: `available_at` = acceptance time. Manual flags and press numbers: append-only
  `config/events_manual.yaml` (created with the first entry), hindsight entries
  `backfilled: true` and excluded from tests.

**Code (§15.2)**
- mypy strict, no `Any` in public signatures, `# type: ignore` only with code and reason.
- Small pure numerical functions, no module-level mutable state. Never `datetime.now()` or
  `date.today()` in engine code: take the as-of date. Parameterised SQL only.
- float64, compare with tolerance, no NaN in a score. Pass in a seeded `numpy.random.Generator`.
- Exceptions from `SecondDerivativeError`; no bare or swallowed excepts. structlog, never
  `print`; never log secrets, emails, positions or licensed raw values.
- Names carry units (`lead_weeks`, `prob` 0-1, `score` 0-100). Docstrings: result, units, and
  what "as of" means.

**Traps**
- The grid is `datetime64[s]`, Parquet caches return `[us]`: `.as_unit("s")`.
- Bug injection: mutate a whole expression; half-changed lines survive via index alignment.
- Pooled surrogate tests: month-end rows only (`panel.pooled_m3`), 5x faster.
- Sector periods: date by `first_available_at` (`proxy_lag_days` moves only that).
- A test that changes directory must load config first: config paths are relative.
