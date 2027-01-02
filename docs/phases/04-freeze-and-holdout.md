# Phase 4 — Freeze and holdout
Goal: everything is frozen (`git tag frozen-v1`) and the holdout (US 2000-2026 and the 8
held-out markets) is opened exactly once, with every result reported as it is.
Plan approved by the owner 2026-12-19; full original text in
`docs/archive/phases/04-freeze-and-holdout-original-plan.md`; decisions and test designs in
`spec/decisions.md` (2026-12-19 to 2026-12-22).

This is the one irreversible step. Nothing runs on holdout data until the owner has given two
separate yeses: one for the tag, one for the opening (§2 rule 3).

## Implements
§2 rule 3, §10 protocols 5-7, §10c.7 (holdout grades), §19.2 (outcome tables), §13 phase-4 gate.

## Out of scope for this phase
Web pages (phase 5); anything public; re-tuning of any kind after a result is seen.

## Touches
`backtest/holdout.py` (guard), `backtest/holdout_run.py` (components), `backtest/window.py`,
`sd freeze-check`, `sd holdout-run [--dry-run] [--component]`. Relies on, and must not change:
scores, analogs, sectors, volatility and portfolio code (a change makes every report stale).

## Steps
0. **Pre-freeze decisions.** (a) lag floor: done 2026-12-20, PRs #124-126, no verdict or grade
   changed. (b) sector scorecards v2: run again 2026-12-30 and 2027-01-01. (c) trigger-tag
   review: done 2026-12-31, kept as descriptions, known errors corrected. (d) the 3c-ii margin gate does not have to finish first.
1. **Guard and freeze check:** built (PR #128). The guard logs an opening before computing;
   `sd freeze-check` is strict: every report must be generated at HEAD's `src` and `config`, so
   all reports are regenerated after the last code change, right before the tag (scorecards v2
   alone ~15.6 h).
2. **Dry run on training data** (window moved to 1975-1999; reports to a scratch folder, not
   committed). Every component is built and has run on its own:

   | Component | PR | Dry run of 2026-12-31 | Notes |
   |---|---|---|---|
   | `market_scores` | #130 | 831 s | Bottoming not scored: its history starts in 1972, too late for a 1975 fit |
   | `volatility` | #131 | 203 s | 1995 fit |
   | `portfolio` | #133 | 135 s | reproduces `phase3c_gate.csv` rows 1975-1999; conditioned variant not run |
   | `analogs` | #135 | 922 s | mostly the score panel (the cache ends 1999); forward at blend 0.5, min similarity 25, no leave-one-out |
   | `scorecards` | #137 | 2,936 s | full cards for the 11 hurdle passers and 6 positive controls (6 graded), the rest descriptive; negatives 3.5% p<0.05 |
   | `sectors` | #139, #140 | 5,992 s | no indicator passed a hurdle: full cards for the 5 positive controls only (5 graded); negatives 2.9% p<0.05 |
   | `heldout_markets` | #142 | 370 s | whole history; FRED fetched inside the guard into an in-memory store, 101-day lag floor |
   | `recession_curve` | #195 | 17 s | the chance the app shows, 1975 fit; rehearsed on made-up values |
   | `sector_ranking` | #195 | 12 s | the order the app shows; rehearsed on made-up values |

   `backtest/window.py` (PR #129) is neutral: reports reproduce. Outcome tables are not opened
   (owner, 2026-12-20). **Done 2026-12-31:** all 9 on one commit (`e01c3c0`), 13 workers, 3 h 10 min in
   all, no fault. The opening should take about as long.
3. **Freeze (owner approves the tag): done 2027-01-02.** caches rebuilt and all reports regenerated
   (done 2027-01-01, no verdict changed), `sd freeze-check` passes on `main`, then
   `git tag frozen-v1`; hash and data snapshot in `reports/frozen_v1.md`. Check: tag pushed;
   never moved (§15.4).
4. **Open the holdout once (owner approves), at a weekend or after the evening ingestion: done 2027-01-02, `scorecards` lost.** `sd holdout-run` through the guard, all
   components. Run it from the main checkout while `main` is the tag's commit, as the dry run was: it has the FRED key and the
   caches (volatility needs the score cache), and a copied data folder was never tried. It holds the store for ~3 h. The guard
   logs each component **before** computing, so a crash spends that component; those not reached stay unopened and need
   `--component`. Output to a file, not a pipe. Commit `reports/holdout_log.md` at once: the guard knows only that file. The
   live FRED download was tried on the discovery markets on 2027-01-02 (33 series, 18 s). `reports/holdout_v1.md` is written by
   hand from `reports/holdout/*.md`. Check: `reports/holdout_v1.md` and per-component tables committed;
   `reports/holdout_log.md` shows one opening; failures reported as they are.
5. **Robustness:** the full-history walk-forward (refit each January on all earlier data, §10
   protocol 5) beside the holdout result. Check: reported beside, never blended.
6. **Owner review:** launch path, narrower product, or stop (the phase-4 gate). Check: the
   owner's choice in `spec/decisions.md`.
7. **Production refit** (`production-v1`, §10 protocol 6), only after step 6. Check: tag and
   report.

## Done when
- [x] The full dry run ended with every component complete and its time recorded (2026-12-31).
- [x] `sd freeze-check` passes on the commit tagged `frozen-v1` (`9c328f0`, 2027-01-01).
- [x] `reports/holdout_log.md` shows exactly one opening per component.
- [x] `reports/holdout_v1.md` is committed, including what failed.
- [ ] The owner's choice after the review is recorded in `spec/decisions.md`.

## Open questions
Whether `scorecards`, lost without a result, is run again as `frozen-v2` (a "second look"). Settled by the owner on
2026-12-31 (`spec/decisions.md`): three panels revised before 2000 (`global_equity_breadth`,
`state_diffusion`, `state_labor_stress`) stay "not tested"; three old `m7` reports are exempt from the
freeze check; the volatility letter needs both benchmarks beaten for an A or B; trigger tags are
descriptions only.
