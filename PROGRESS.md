# Progress and handoff

Read after CLAUDE.md at the start of every session; update in place at the end (replace stale
lines, no diary; ≤ 150 lines, CLAUDE.md §18). Decisions and reasons go in `spec/decisions.md`;
traps go in CLAUDE.md "Known failure modes".

_Last updated: 2026-12-20 (phase 4 step 1 built; step 2 next)._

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
8. **Phase 3d (volatility outlook, spec/20):** plan approved 2026-12-17 (`docs/buildplan.md`
   §13 "Phase 3d work breakdown", 7 steps). Step 1 built 2026-12-17 (`sd vol-data`: VXO
   and the CPI, jobs-report and FOMC calendar, owner's rule; ingested into the market store).
   Open item: upcoming CPI and jobs-report dates for live readings (FRED lists past dates
   only). Step 2 built 2026-12-18 (`volatility/realised.py`, `config/volatility.yaml`):
   target and trailing realised variance on NYSE windows, Parkinson and Garman-Klass inputs.
   Finding: the S&P 500 high and low are not the index's own range before 1982-04-21, so
   range inputs start then (`spec/decisions.md` 2026-12-18). Step 3 built 2026-12-18
   (`volatility/models.py`; forms pre-registered in `spec/decisions.md` 2026-12-18, no fit on
   real data yet). Step 4 built 2026-12-18 (`volatility/forecast.py`, `evaluate.py`,
   `sd vol-walkforward`, `sd vol --as-of`; `reports/volatility_walkforward.md`; design fixed
   in `spec/decisions.md` first). **Result: `vol_implied` is published at 9, 30 and 93 days**
   (no rung beat it at p < 0.10; closest: `vol_har_iv_mood` at 9 days, p 0.105; `vol_har` at
   93 days, +9.6% QLIKE skill, p 0.13). Not shown to the owner yet. Consequence for the step-7
   gate (published model beats `vol_ewma` and `vol_garch`, DM p < 0.10, every window):
   `vol_implied` beat `vol_garch` at 9 days only (p 0.08; 0.12 at 30, 0.63 at 93), so the gate
   is likely not met. Live CRS and regime stop in 1999 (score cache), so `vol_har_iv_x` has no
   live reading; `sd vol` reruns the walk-forward (~3 min, holds the store). Live log not built
   (step 6). Step 5 built reduced 2026-12-18 (owner): matching Cboe index next to the forecast
   and range, difference in points, price sentence; no percentile, words or "gap before".
   First live read (2026-12-17): 30-day forecast 15.8% (median) against VIX 23.8 and realised
   26-29%: the 1990s-fitted `vol_implied` sits low in a volatile market. Show the owner.
   Step 6 built 2026-12-18: level calculator (`volatility/touch.py`, `sd vol --level --by`),
   live log (`livelog.py`, `data/live/live_log.jsonl`, hash-chained) and `sd vol-daily`, run by
   `ops/run-job.sh daily` after ingestion (first real entry expected at the 2026-12-18 18:30
   run; check `data/logs/vol-daily.log`). Step 7: **gate not met** 2026-12-18
   (`reports/volatility_gate.md`): `vol_implied` (published at every window) fails to beat
   `vol_garch` at 30 days (p 0.12) and both benchmarks at 93 days; the 93-day 80% range is
   missed in 52% of 31 windows (Kupiec rejects after Holm); grades C (9 days), U, U. The
   calculator beats implied lognormal chances below the market (Brier skill +0.05 to +0.21)
   but not `vol_ewma`'s at 93 days, and zero drift underpredicts upside touches in the 1990s.
   Owner chose (2026-12-18): keep it private and labelled; 93-day range withheld
   (`range_shown_calendar_days`). Phase 3d closed.

9. **Phase 4 (freeze and holdout):** plan approved 2026-12-19 (`docs/buildplan.md` §13 "Phase 4
   work breakdown"; step-0 decisions in `spec/decisions.md` 2026-12-19). **Step 0(a) done
   2026-12-20** (lag floor, PRs #124-126; no verdict or grade changed). **Open, for the owner:**
   `global_equity_breadth`, `state_diffusion`, `state_labor_stress` are "not tested" (pre-2000
   panel revisions force the live path, which does not read panels; none is in a score): fix
   before the freeze, or freeze them as not tested. **Step 1 built 2026-12-20** (`backtest/holdout.py`, `sd freeze-check`; design in
   `spec/decisions.md` 2026-12-20): the guard logs an opening before computing and refuses off the
   tag, on a tree changed outside `reports/`, or on a second opening. `sd freeze-check` is strict:
   every report must be generated at HEAD's code, so all reports are regenerated after the last
   code change, right before the tag (scorecards v2 alone ~15.6 h). It fails now on purpose (stale
   reports, `vol` cache). **Next: step 2** (dry run of the holdout pipeline on 1975-1999; needs
   `sd holdout-run` built with a training window). The `frozen-v1` tag and the holdout opening
   need the owner's separate yes. Trigger-tag review (step 0(c)) is the owner's.
10. **Daily job:** 2026-12-18 daily run was red (eia.gov HTTP 403 on the two EIA datasets; the
   URL answered 200 an hour later); check the next runs. The live log has its first entry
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
