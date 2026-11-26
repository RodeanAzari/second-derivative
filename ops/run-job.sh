#!/usr/bin/env bash
# Run one scheduled ingestion job (daily | weekly) inside WSL. Windows Task Scheduler launches it
# (ops/windows/register-tasks.ps1; docs/operations.md). Output goes to data/logs/ (gitignored).
set -euo pipefail
job="${1:?usage: run-job.sh daily|weekly}"
cd "$(dirname "$0")/.."
mkdir -p data/logs
exec "$HOME/.local/bin/uv" run --frozen sd jobs run "$job" >>"data/logs/jobs-$job.log" 2>&1
