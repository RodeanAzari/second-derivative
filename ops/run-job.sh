#!/usr/bin/env bash
# Run one scheduled ingestion job (daily | weekly) inside WSL. Windows Task Scheduler launches it
# (ops/windows/register-tasks.ps1; docs/operations.md). Output goes to data/logs/ (gitignored).
# After the daily ingestion, the volatility reading runs on its own (`sd vol-daily`): its failure
# never changes the ingestion run's record, but it emails and makes this script exit non-zero.
# Both jobs end by bringing the web app's files up to date (`sd ui-data`), on whatever is stored.
set -uo pipefail
job="${1:?usage: run-job.sh daily|weekly}"
cd "$(dirname "$0")/.." || exit 2
mkdir -p data/logs
uv="$HOME/.local/bin/uv"
"$uv" run --frozen sd jobs run "$job" >>"data/logs/jobs-$job.log" 2>&1
status=$?
if [ "$job" = "daily" ]; then
    "$uv" run --frozen sd vol-daily >>"data/logs/vol-daily.log" 2>&1
    vol_status=$?
    if [ "$status" -eq 0 ]; then status=$vol_status; fi
fi
"$uv" run --frozen sd ui-data >>"data/logs/ui-data.log" 2>&1
ui_status=$?
if [ "$status" -eq 0 ]; then status=$ui_status; fi
exit "$status"
