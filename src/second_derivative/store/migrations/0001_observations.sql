-- Raw observations, one row per (series, period, publication time). CLAUDE.md §5.
-- Timestamps are stored as naive UTC; the store module converts to and from America/New_York.
-- Append-only: rows are never updated; a revision is a new row with a later available_at.
CREATE TABLE observations (
    series_id    TEXT      NOT NULL,  -- e.g. 'fred:T10Y3M'
    period_date  DATE      NOT NULL,  -- the period the value describes
    available_at TIMESTAMP NOT NULL,  -- when it became public (UTC)
    value        DOUBLE    NOT NULL,
    vintage      DATE,                -- ALFRED realtime_start where applicable
    source       TEXT      NOT NULL,
    ingested_at  TIMESTAMP NOT NULL,  -- when we stored it (UTC)
    PRIMARY KEY (series_id, period_date, available_at)
);
