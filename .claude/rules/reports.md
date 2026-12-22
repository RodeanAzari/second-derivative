---
paths:
  - "reports/**"
  - "src/second_derivative/backtest/**"
---
# Rules for reports and gates
- `reports/` is generated, never hand-edited. Each report carries git hash, data snapshot and
  library versions.
- Regenerate from a clean tree after committing the code (else the hash is `-dirty`), delete an
  untracked old copy first, and commit the report separately.
- Test design goes into `spec/decisions.md` before the run; nothing changes after seeing numbers.
  A failed gate goes to the owner (kill criteria, `docs/buildplan.md` §13), never tuned.
- Every gate before phase 4 uses the pre-2000 walk-forward only. Every scorecard run includes
  negative and positive controls.
- Any change under `src/` or `config/` makes every report stale for `sd freeze-check`.
