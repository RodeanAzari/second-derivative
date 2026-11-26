-- One row per scheduled job run (CLAUDE.md §15d "Every job writes a run record"). Append-only.
CREATE TABLE job_runs (
    run_id        TEXT      NOT NULL PRIMARY KEY,
    job           TEXT      NOT NULL,              -- 'daily' | 'weekly'
    started_at    TIMESTAMP NOT NULL,              -- UTC
    finished_at   TIMESTAMP NOT NULL,              -- UTC
    code_hash     TEXT      NOT NULL,
    datasets      INTEGER   NOT NULL,              -- datasets the job tried to download
    rows_written  BIGINT    NOT NULL,
    failed        TEXT      NOT NULL,              -- JSON list of "source:dataset: error"
    stale         TEXT      NOT NULL,              -- JSON list of unhealthy series ids
    status        TEXT      NOT NULL,              -- 'green' | 'red'
    alert         TEXT      NOT NULL               -- 'none' | 'sent' | 'not_configured' | 'failed: <type>'
);
