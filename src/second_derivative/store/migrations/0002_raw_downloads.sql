-- Every raw download, kept unchanged on disk with its checksum (CLAUDE.md §15.6).
-- A download identical to the previous one for the same (source, name) is not stored again.
CREATE TABLE raw_downloads (
    path          TEXT      NOT NULL PRIMARY KEY,  -- relative to the data directory
    source        TEXT      NOT NULL,
    name          TEXT      NOT NULL,              -- e.g. 'VIX_History.csv', 'CPIAUCSL_p0.json'
    url           TEXT      NOT NULL,              -- never carries an API key
    sha256        TEXT      NOT NULL,
    size_bytes    BIGINT    NOT NULL,
    downloaded_at TIMESTAMP NOT NULL               -- UTC
);
