Finished; kept as the record, not loaded. Section numbers are global (map in `docs/buildplan.md` §0).

### Phase 1 work breakdown
One PR-sized step each. Show the owner after steps 4, 9 and 13.

| # | Step | Done when |
|---|---|---|
| 1 | Scaffold: `pyproject.toml` (uv), ruff, mypy, pytest, CI, `.env.example`, package skeleton (§4) | CI green on an empty test |
| 2 | Store: `observations`, `asof()`, vintages; conventions module (calendar, weekly grid, staleness, coverage) | No-look-ahead property test passes on synthetic data with revisions |
| 3 | Ingestion v0: FRED/ALFRED client with vintages, prices, Shiller, Fed EBP, Cboe, French; data-health checks; if the sandbox blocks the network, write the jobs and have the owner or GitHub Actions run them (§11) | `reports/data_readiness.md` reproduces the §11 readiness table from real downloads: history start, vintages found, row counts, gaps |
| 4 | Labels and event library v0: CRS/BRS/RRS labels, drawdown episodes, base rates at 1/3/6/12 months | `reports/events_v0.md` lists every episode from prices (replacing the from-memory depths in §10) with the base rates. **Show owner.** |
| 5 | Transforms, normalisation and YAML loader for the §8.1 indicators | One fixture test per transform; YAMLs validate against the §6 schema |
| 6 | Validation core: metrics, bootstraps (M1), purged walk-forward, CPCV, leave-one-episode-out | Unit tests against hand-computed fixtures |
| 7 | Monte Carlo: M2, M3 (IAAFT, multivariate), M4, M5, M6 controls | Positive controls pass and negative controls fail on synthetic data |
| 8 | Simulation study M7 with the real event counts and each indicator's real persistence, including regime-switching nulls; **freeze the hurdles; assign held-out markets by seed** (§0 decision 1) | `reports/m7_v1.md`: test size at or below nominal, realised false discovery rate ≤ 10%, bootstrap coverage, noise line; hurdles and seed committed |
| 9 | Baselines (§10): base rate, volatility-only, drawdown state, 200-day rule, yield curve, Baa spread, each with a scorecard | `reports/baselines_v1.md`. **Show owner.** |
| 10 | Training scorecards, Accuracy Scores and grades for the MVP indicators; graveyard v0 | Every §8.1 indicator has a scorecard from training samples only |
| 11 | Composite: categories, weights, joint Correction/Bear calibration (ordered logit), coverage, attribution. **Since 2026-11-21: percentile display, no calibration** (`spec/decisions.md`) | Contributions sum to the score change (property test); Bear Risk ≤ Correction Risk applies only once the scores are probabilities |
| 12 | Phase-1 gate report: pre-2000 walk-forward of Correction and Bear Risk against the baselines, with and without `lookahead_risk` indicators | `reports/phase1_gate.md` |
| 13 | **Show owner. Stop until the owner approves phase 2.** | — |
