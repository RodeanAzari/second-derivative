# Progress and handoff

Read after CLAUDE.md at the start of every session; update in place at the end (replace stale
lines, no diary; ≤ 150 lines, CLAUDE.md §18). Decisions and reasons go in `spec/decisions.md`;
traps go in CLAUDE.md "Known failure modes".

_Last updated: 2026-12-08 (phase 3c-i step 5 code; docs trimmed)._

## Where we are

- **Phase 2:** built; gate (`reports/phase2_gate.md`) not met only because data health needs
  two green weeks of scheduled runs. Earliest pass: window 2026-11-27 to 2026-12-10 (6 of 8
  weekdays 12-01..12-10 green and Saturday 12-05's weekly run green; rule in
  `ingest.schedule.green_verdict`; a day the PC was off is neutral).
- **Phase 3 (analogs):** closed. Gate not met (coverage yes, skill no); analogs shown as
  history labelled "no forecast skill" beside the equal-weight benchmark.
- **Phase 3b (sectors):** closed. Gate not met (0 of 13 sectors); sector scores and Theme
  Stress hidden; sector analogs as history (`sd analog --sector <id> --as-of`).
- **Phase 3c-i (portfolio):** steps 1-4 merged (`portfolio/`, `sd portfolio history|outlook|
  replay`). **Step 5 (gate) code written on branch `feat/phase3c-gate`**:
  `backtest/portfolio_gate.py`, `validation/coverage.py` (Kupiec, Christoffersen, Wilson),
  `validation/tests.holm`, optional block-start weights in `engine.block_indices`,
  `uv run sd phase3c-gate [--workers 8]` writing `reports/phase3c_gate.md` and `.csv`. Design
  pre-registered in `spec/decisions.md` 2026-12-08; owner chose (2026-12-08, before any
  number) to pool horizons per origin for the conditioned variant's DM test. Build choices to
  record in `spec/decisions.md` when the PR lands: origins also need a known bill rate (1.5x)
  and 252 days of the portfolio's own returns (benchmark); unlabelled days and days without a
  stock-bond correlation get no conditioning weight; Correction Risk's probability from the
  last weekly score on or before the origin; volatility benchmark via the exact transform
  1 - exp(-sigma x M) of one set of 10,000 standard-walk paths.

## Next steps, in order

1. Finish phase 3c-i step 5: PR the gate code (local checks stated, CI blocked), merge, then
   run `uv run sd phase3c-gate` from a clean `main` (needs the market score cache matching the
   code; a few minutes to load, then ~10 min with 8 workers), commit the report separately,
   **show the owner** (kill criteria if a cell fails; nothing tuned after the run).
2. **On or after 2026-12-10:** `uv run sd jobs status`, then `uv run sd phase2-gate`; show the
   owner the phase-2 gate report, the graveyard and the operations step.
3. Phase 3c-ii (the owner's own positions, private, read-only; §9c, CLAUDE.md §2 rule 11)
   after the 3c-i gate: plan its work breakdown in `docs/buildplan.md` §13 first.

## Waiting on the owner

- **Trigger tags** in `config/episode_tags.yaml` / `reports/events_v1.md` (judgment, entered
  with hindsight). Check: most sources read from search snippets; three URLs did not answer a
  script (ANU CAMA 1962, FRASER ERP 1991, NPR Penn Square); `oil` on 2015-16 is a collapse not
  a spike; `policy` on 1987; `rate_shock` on the 1981-11 leg is backdrop; `spx-leg-1957-07-15`
  cites a MOAF Asian-flu page for Sputnik; the 1957 TIME source does not mention stocks; 2002
  accounting scandals fit no tag.
- **Sector scorecards v2 rerun?** Five pre-1970 replication p values in
  `reports/sector_scorecards_v2.md` are wrong (multivariate IAAFT bug fixed 2026-12-07, no grade
  changes); a rerun takes ~38 h.
- **Price quotes** for sector volume and option data (CRSP, Cboe DataShop): drafts given to the
  owner; nothing sent by Claude.
- **Upcoming catalysts** (§19.14, phase 5): earnings-date source open; needs sector membership
  lists (§0 decision 3).
- **Second desktop** memory test (it crashed three times on deterministic jobs).
- Smaller: re-stamp NOAA rows stored before 2026-11-26 (suggested: leave them); add
  `sd jobs test-email` (offered); basket power after Benjamini-Hochberg; 171 publication lags
  shorter than ALFRED delays; baselines review.

## Results that shape later work

- No score beats its baselines before 2000; all five scores are in percentile display.
- Only `mood_safe_haven` (Bottoming) and `coppock_curve` (Rebound) earned a market grade; 86
  rejected (`reports/graveyard_v1.md`). Sector: one grade C
  (`sector_drawdown_52_week_high`, Sector Bottoming), everything else U.
- Regime machine computed and logged, hidden.
- Sector Correction Risk tracks market Correction Risk (correlation 0.90).
- `us_equity_150` was never liquidated in its 16 pre-2000 declines (monthly reset to 1.5x sells
  stock after each down month).
- ALFRED rule widened 2026-12-01 (periods before a series' first vintage are lag-stamped
  history, except `model_history`): market reports made before then would differ slightly on
  rerun.
