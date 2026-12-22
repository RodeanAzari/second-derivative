# Progress and handoff

Read after CLAUDE.md at the start of every session; update in place at the end (replace stale
lines, no diary; ≤ 150 lines, CLAUDE.md §18). Decisions and reasons go in `spec/decisions.md`;
traps go in CLAUDE.md "Known failure modes".

_Last updated: 2026-12-22 (phase 4 step 2: every holdout component built; full dry run next)._

## First, at the start of the next session (owner, 2026-12-22: before continuing)

1. **EIA key.** Ask the owner to register the free key (https://www.eia.gov/opendata/register.php)
   and add `EIA_API_KEY=...` to `.env` (never print it). Then fix the daily job (Next steps 10).
2. **Freeze yes.** Ask how the owner wants to handle the `frozen-v1` tag and the one holdout
   opening: each needs the owner's separate yes, given after the full dry run. Settle the
   freeze questions under "Waiting on the owner" first (three not-tested indicators in Next
   steps 9, six old reports, volatility letter, sector v2 rerun). Then the full dry run.

## Where we are

- **Phase 2:** closed. Gate **met** 2026-12-16 (`reports/phase2_gate.md`: every run green
  2026-12-02 to 2026-12-15; scores in percentile display; graveyard produced). Not yet shown
  to the owner.
- **Phase 3 (analogs):** closed. Gate not met (coverage yes, skill no); analogs shown as
  history labelled "no forecast skill" beside the equal-weight benchmark.
- **Phase 3b (sectors):** closed. Gate not met (0 of 13 sectors); sector scores and Theme
  Stress hidden; sector analogs as history (`sd analog --sector <id> --as-of`).
- **Phase 3c-i (portfolio):** closed. **Gate met** and accepted by the owner (2026-12-09) with
  a label: every drawdown forecast shows how often its 1-in-10 figure was exceeded before 2000
  (`portfolio_gate.exceedance_note`, in `sd portfolio outlook`). Gate (2026-12-08,
  `reports/phase3c_gate.md`, `uv run sd phase3c-gate`, ~6 min with 8 workers; design and build
  choices in `spec/decisions.md` 2026-12-08): 0 of 32 Kupiec/Christoffersen tests reject after
  Holm. **Weakness to show the owner:** every stock-heavy cell is exceeded more often than 10%
  (12-16% at the 90th percentile, ~7% at the 95th; raw Kupiec p < 0.05 for `us_equity` and
  `us_equity_150` at 1m and 6m and the S&P index at 1m): the engine slightly understates
  equity tails; only Holm keeps them from rejecting. It beats the volatility-scaling benchmark
  on pinball loss slightly (pooled DM p 0.03 for 60/40, 0.09 for all stocks). The conditioned
  variant (Correction Risk) keeps coverage but is worse in all 4 portfolios: not adopted,
  logged, as pre-registered.

## Next steps, in order

1. **Show the owner** the phase-2 gate report, the graveyard and the operations step.
2. **Phase 3c-ii step 1** closed 2026-12-16: the owner's real Flex report imports and `show`
   matches the IBKR screen. Flex query sections: Account Information, Cash Report, Net Asset
   Value (NAV) in Base, Open Positions (summary). **Activity Flex has no margin section**, so the
   maintenance requirement and excess liquidity come from the Web API (below). The owner runs
   these commands in their own terminal: holdings never enter the conversation.
3. **Step 2:** Flex part built (`sd positions fetch`, `positions/flex_web.py`; protocol from
   IBKR's v3 docs via search snippets and the `ib-flex` client, IBKR's pages refuse automated
   reads); waits on one live fetch by the owner. Margin part verified 2026-12-16 (`sd positions margin`,
   `positions/gateway.py`): the owner's live read through the local Client Portal Gateway
   matches IBKR's maintenance margin and excess liquidity. Gateway notes for the owner: open
   `https://localhost:5000` (plain http is reset), 2FA through IBKR Mobile, run `sd` in a
   second terminal, stop the gateway after the read.
4. **Step 3** verified 2026-12-16: `uv run sd positions factors --update` on the owner's
   holdings: every holding has a Yahoo ticker and a sector, no download failed.
5. **Step 4** verified 2026-12-17: `sd positions relative` ran on the owner's holdings, all
   measured, nothing implausible.
6. **Step 5** verified 2026-12-17: `sd positions outlook` ran on the owner's holdings.
7. **Step 6** built (`sd positions margin-outlook [--as-of]`, `positions/margin_risk.py`;
   gate part 1 fixed in `spec/decisions.md` 2026-12-17, owner's choice: a scale per account
   fitted on the first evening margin read, then at least 5 later evening reads each within
   10% of IBKR's requirement). Waits on the owner: about 5 evening reads over 2-3 weeks, each
   `sd positions margin` after 16:00 ET plus that day's Flex report imported (a read taken
   while the market is open never pairs). Steps 7-9 (options, bonds and futures, crypto)
   moved to extensions (owner, 2026-12-17: only stocks held). Step 10 (the 3c-ii gate report)
   needs the reads.
8. **Phase 3d (volatility outlook, spec/20):** closed 2026-12-18, **gate not met**
   (`reports/volatility_gate.md`; walk-forward in `reports/volatility_walkforward.md`):
   `vol_implied` published at 9, 30 and 93 days fails to beat `vol_garch` at 30 days and both
   benchmarks at 93; the 93-day range misses 52% of windows; grades C, U, U. Owner: kept private
   and labelled, 93-day range withheld. Built: `sd vol-data`, `sd vol-walkforward`, `sd vol
   --as-of [--level --by]`, live log (`data/live/live_log.jsonl`) and `sd vol-daily` in the daily
   job. Open: upcoming CPI and jobs-report dates for live readings. First live read (2026-12-17):
   30-day forecast 15.8% against VIX 23.8 (the 1990s fit sits low); not shown to the owner yet.
9. **Phase 4 (freeze and holdout):** plan approved 2026-12-19 (`docs/buildplan.md` §13 "Phase 4
   work breakdown"; step-0 decisions in `spec/decisions.md` 2026-12-19). **Step 0(a) done
   2026-12-20** (lag floor, PRs #124-126; no verdict or grade changed). **Open, for the owner:**
   `global_equity_breadth`, `state_diffusion`, `state_labor_stress` are "not tested" (pre-2000
   panel revisions force the live path, which does not read panels; none is in a score): fix
   before the freeze, or freeze them as not tested. **Step 1 built 2026-12-20** (`backtest/holdout.py`, `sd freeze-check`, PR #128):
   the guard logs an opening before computing; `sd freeze-check` is strict (every report generated
   at HEAD's code, so all reports are regenerated after the last code change, right before the
   tag; scorecards v2 alone ~15.6 h). **Step 2 in progress** (owner 2026-12-20: outcome tables not
   opened; held-out markets via the international indicator versions only; build order in
   `spec/decisions.md`). Built: `backtest/window.py` (PR #129, neutral: reports reproduce);
   `sd holdout-run [--dry-run] [--component]` with `market_scores` (PR #130; dry run 1291 s) and
   `volatility` (PR #131; dry run 204 s, 1995 fit), `portfolio` (PR #133; dry run 85 s,
   reproduces `phase3c_gate.csv` rows 1975-1999; conditioned variant not run), `analogs` (PR
   #135; dry run 22 min, mostly the score panel, which it computes since the cache ends 1999;
   forward at blend 0.5 / min similarity 25, no leave-one-out), `scorecards` (PR #137; dry run
   147 min at 14 workers; full cards for the 3 hurdle passers plus positive controls, the rest
   descriptive and capped by training; K from one frozen Firth fit from 1970); designs
   pre-registered in `spec/decisions.md` 2026-12-20; `sectors` (PR #139 gate study, PR #140
   scorecards; one component, one report; dry run 18 h 49 min at 14 workers, almost all LOEO
   on the 9 full cards; positive controls 5 of 5 graded, negatives 2.9% p<0.05);
   `heldout_markets` (PR #142; whole history, owner 2026-12-22; FRED fetched inside the guard
   into an in-memory store, 101-day lag floor; dry run 14 min on the discovery markets'
   raw pages). Every component is built. **Next:** the full dry run (all 7, ~22 h: needs a
   slot clear of 18:30 and Sat 10:00), then the freeze steps. Caches `sector_scores`
   and `analog_gate` are stale (rebuilt at the freeze; not used by the scheduled jobs). The `frozen-v1` tag and the opening need the
   owner's separate yes. Trigger-tag review (step 0(c)) is the owner's.
10. **Daily job:** red on 2026-12-18 and 2026-12-21, both from eia.gov HTTP 403 on the two EIA
   datasets; www.eia.gov now blocks our client site-wide (Akamai "Access Denied"; the failing
   file is the MER rig-count table, which fails the whole `eia` fetch). Fix: move the five EIA
   series to api.eia.gov v2; **waits on the owner's free key** (`EIA_API_KEY` in `.env`);
   check API values equal the stored rows before merging. The live log has its first entry
   (2026-12-18, includes the 93-day range, written before it was withheld).

## Waiting on the owner

- **3c-ii:** one live `sd positions fetch` (Flex token); whether any ETF held is leveraged or
  inverse (step 5 models daily reset if so).
- **Trigger tags** in `config/episode_tags.yaml` / `reports/events_v1.md` (judgment, entered
  with hindsight). Check: most sources read from search snippets; three URLs did not answer a
  script (ANU CAMA 1962, FRASER ERP 1991, NPR Penn Square); `oil` on 2015-16 is a collapse not
  a spike; `policy` on 1987; `rate_shock` on the 1981-11 leg is backdrop; `spx-leg-1957-07-15`
  cites a MOAF Asian-flu page for Sputnik; the 1957 TIME source does not mention stocks; 2002
  accounting scandals fit no tag.
- **Volatility holdout letter:** A >= 70, B >= 50, C >= 25 from the Accuracy Score alone
  (pre-registered 2026-12-20; A/B extra conditions exist only for indicators). Amend before the
  freeze if wanted.
- **Freeze: six old reports** fail `sd freeze-check` (code changed since they were made):
  `baselines_v1`, `events_v1`, `m7_v1`, `m7_pooled_v1`, `sectors_v1`, `sector_scorecards_v1`
  (batch 1; decision (b) covered only v2). Rerun each or exempt it in `holdout.NOT_CHECKED`.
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
