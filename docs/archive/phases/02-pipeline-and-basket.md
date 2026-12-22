Finished; kept as the record, not loaded. Section numbers are global (map in `docs/buildplan.md` §0).

### Phase 2 work breakdown
One PR-sized step each (steps may take several PRs). The phase-2 gate is in the roadmap table above.

| # | Step | Done when |
|---|---|---|
| 1 | Wave 1 of the candidate basket and Market mood pre-registered in batches (nothing tested until all are in); negative and positive controls built into every scorecard run; one scorecard run over the MVP, margin and wave-1 indicators | `reports/scorecards_v2.md`: controls behave (negatives fail at chance, positives pass). **Done 2026-11-25** |
| 2 | Recession, Bottoming and Rebound scores from the graded indicators (§7), each in percentile or probability display as its evidence allows | Pre-2000 walk-forward of each score against its baselines (§10) |
| 3 | Trend metrics and score read-outs (§7): level, 4- and 13-week change, slope, acceleration, streak | Property tests; read-outs reproduce from cached as-of outputs |
| 4 | Regime machine (§7, `config/regime.yaml`) | Thresholds frozen on pre-2000 data; states listed for every pre-2000 episode |
| 5 | Automated jobs (daily and weekly ingestion, run records, failure email) and vintages | Data health green for 2 consecutive weeks |
| 6 | Graveyard report and the phase-2 gate report | `reports/graveyard_v1.md` and `reports/phase2_gate.md`. **Show owner** |
