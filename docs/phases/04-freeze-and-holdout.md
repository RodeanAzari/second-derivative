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
   changed. (b) sector scorecards v2: not rerun, the known error is stated. (c) trigger-tag
   review: the owner's, open. (d) the 3c-ii margin gate does not have to finish first.
1. **Guard and freeze check:** built (PR #128). The guard logs an opening before computing;
   `sd freeze-check` is strict: every report must be generated at HEAD's `src` and `config`, so
   all reports are regenerated after the last code change, right before the tag (scorecards v2
   alone ~15.6 h).
2. **Dry run on training data** (window moved to 1975-1999; reports to a scratch folder, not
   committed). Every component is built and has run on its own:

   | Component | PR | Dry run | Notes |
   |---|---|---|---|
   | `market_scores` | #130 | 1291 s | |
   | `volatility` | #131 | 204 s | 1995 fit |
   | `portfolio` | #133 | 85 s | reproduces `phase3c_gate.csv` rows 1975-1999; conditioned variant not run |
   | `analogs` | #135 | 22 min | mostly the score panel (the cache ends 1999); forward at blend 0.5, min similarity 25, no leave-one-out |
   | `scorecards` | #137 | 147 min, 14 workers | full cards for the 3 hurdle passers and positive controls, the rest descriptive and capped by training; K from one frozen Firth fit from 1970 |
   | `sectors` | #139, #140 | 18 h 49 min, 14 workers | almost all leave-one-episode-out on the 9 full cards; positive controls 5 of 5 graded, negatives 2.9% p<0.05 |
   | `heldout_markets` | #142 | 14 min | whole history; FRED fetched inside the guard into an in-memory store, 101-day lag floor |
   | `recession_curve` | #195 | under 10 s | the chance the app shows, 1975 fit; rehearsed on made-up values |
   | `sector_ranking` | #195 | under 10 s | the order the app shows; rehearsed on made-up values |

   `backtest/window.py` (PR #129) is neutral: reports reproduce. Outcome tables are not opened
   (owner, 2026-12-20). **Left:** the full dry run of all 9 together, ~22 h, in a slot clear of
   18:30 weekdays and Saturday 10:00. Check: every component runs end to end; time per
   component recorded.
3. **Freeze (owner approves the tag):** caches rebuilt on `main` (`sector_scores` and
   `analog_gate` are stale), all reports regenerated, `sd freeze-check` passes, then
   `git tag frozen-v1`; hash and data snapshot in `reports/frozen_v1.md`. Check: tag pushed;
   never moved (§15.4).
4. **Open the holdout once (owner approves), at a weekend or after the evening ingestion:** `sd holdout-run` through the guard, all
   components. Check: `reports/holdout_v1.md` and per-component tables committed;
   `reports/holdout_log.md` shows one opening; failures reported as they are.
5. **Robustness:** the full-history walk-forward (refit each January on all earlier data, §10
   protocol 5) beside the holdout result. Check: reported beside, never blended.
6. **Owner review:** launch path, narrower product, or stop (the phase-4 gate). Check: the
   owner's choice in `spec/decisions.md`.
7. **Production refit** (`production-v1`, §10 protocol 6), only after step 6. Check: tag and
   report.

## Done when
- [ ] The full dry run ended with every component complete and its time recorded.
- [ ] `sd freeze-check` passes on the commit tagged `frozen-v1`.
- [ ] `reports/holdout_log.md` shows exactly one opening per component.
- [ ] `reports/holdout_v1.md` is committed, including what failed.
- [ ] The owner's choice after the review is recorded in `spec/decisions.md`.

## Open questions
For the owner, before the tag:
- Recession Risk, if it misses in the holdout: should the page stop giving a chance and show only the
  curve and its history (proposed 2026-12-30)?
- `global_equity_breadth`, `state_diffusion` and `state_labor_stress` are "not tested" (pre-2000
  panel revisions force the live path, which does not read panels; none is in a score): fix
  before the freeze, or freeze them as not tested?
- Six old reports fail `sd freeze-check` because code changed since they were made:
  `baselines_v1`, `events_v1`, `m7_v1`, `m7_pooled_v1`, `sectors_v1`, `sector_scorecards_v1`
  (batch 1; decision (b) covered only v2). Rerun each, or exempt it in `holdout.NOT_CHECKED`?
  The two `m7` ones can only be exempted: they record how the hurdles were frozen, and their code
  was replaced by `m7_v2` (2026-12-28; it is in git at `2f4d795`).
- Volatility holdout letter: A >= 70, B >= 50, C >= 25 from the Accuracy Score alone
  (pre-registered 2026-12-20; A/B extra conditions exist only for indicators). Amend first?
- Sector scorecards v2 rerun (~38 h)? Five pre-1970 replication p values are wrong
  (multivariate IAAFT bug fixed 2026-12-07); no grade changes.
- Trigger tags (`config/episode_tags.yaml`, `reports/events_v1.md`), entered with hindsight.
  Check: most sources were read from search snippets; three URLs did not answer a script (ANU
  CAMA 1962, FRASER ERP 1991, NPR Penn Square); `oil` on 2015-16 is a collapse, not a spike;
  `policy` on 1987; `rate_shock` on the 1981-11 leg is backdrop; `spx-leg-1957-07-15` cites a
  MOAF Asian-flu page for Sputnik; the 1957 TIME source does not mention stocks; the 2002
  accounting scandals fit no tag.
