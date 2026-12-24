# Repair 2 for the sector cards: design, open points settled (2026-12-24)

**Not yet a pre-registration.** The code is on branch `feat/simulated-sectors` (worktree `~/sd-sector-sim`), work in progress. No
AUC of a real sector card has been compared with a path. The final version goes in `spec/decisions.md` before that happens.
Known beforehand: the surrogate p of every sector card (`reports/sector_scorecards_v1.csv`, `_v2.csv`). Four passed their
hurdle: `sector_drawdown_52_week_high` x Bottoming (p 0.0002, the only grade, C) and `dividend_yield_vs_market` x Relative
Opportunity, Relative Risk and Long-run Opportunity (p 0.002-0.004, all grade U).

## Which cards
The 20 indicators that read the `sector` provider: 16 generic (`sg__*`), relative valuation of healthcare, staples and utilities,
and `precious_miners__miners_gold_ratio`; 43 indicator x score tests. The other sector-specific indicators hold no sector price:
surrogate p alone, as for controls. All are tier A or B: 10,000 paths.

## Paths (`backtest/simulated_sectors.py`)
The days `backtest/simulated.py` draws (real to 1949). Everything ends at the grid end, labels included.
- **Ex-dividend price: changed from the draft.** The draft took the drawn total return minus real dollar dividends over the
  simulated price. That is unstable: a lower price raises the yield, which lowers the price again. On 60 paths 42% of industry
  prices reached zero. Now the price return is the drawn day's total return minus that day's own dividends (its month's, spread
  evenly). Dollar dividends stay real, so the yield is the real one over the price scale, as for CAPE. Labels use total returns.
- **Price scale** = simulated over real ex-dividend price at each month's end. Average firm size moves with it, book-to-market
  against it. Firm counts, book equity and dollar dividends stay real. The log scale's spread is 1.7 by 1999.
- **Firm counts and net issuance stay real:** in the real data they hardly move with the sector's past relative return (mean
  correlation over 13 sectors -0.13 to 0.12 for 12, 36 and 60 months; single sectors up to about 0.5, software).
- **Gold moves with the drawn days:** it correlates 0.6 with the miners over 6 months. Its monthly averages are placed mid-month
  and joined by lines; a day brings its step; the path's monthly mean scales the real average.

## Reading a path
Positions of the newest public value per week come once from `features.read_weekly` with the real publication times, so
repair 5 follows by itself. Every path must have the planned dates, or the run stops. Own rules: the explosive-price test
(completed months, then the month so far) and miners over gold (gold months not yet public are left out of later days).

## Statistic
Panels are built by `sector_scorecards.build_panel`, at month ends. Event-weighted mean AUC over the sectors on discovery, 1990s,
1950-1969 and each leave-one-out window that touches discovery (127). p = the larger of surrogate and simulated, for hurdle,
replication and leave-one-out. **Pre-1970 replication:** the surrogate p covers all weeks before 1970, the simulated p only
1950-1969, since every path holds the real data before 1950. Years no path can score give p = 1. Paths with fewer than 3
discovery events at month ends are left out. Noise line: the first 200 paths scored in full in the path workers. Check 2 as
for the market cards.

## Checked so far
- **Check 1, one simulated path in a scratch store, read by the pipeline:** all 35 indicator x sector pairs tried (energy and
  reits for the generic ones) agree: the same missing weeks, values within about 1e-10, every percentile equal.
- **The real days give the real data back,** except Software, whose one missing day gets filled (0.9%).
- `vol_paradox` made faster: values within 1e-16 and ranks unchanged on four series.

## Left, in this order
1. Time a noise path: it did not finish in 110 s on a busy machine, and 200 are needed. A path without it takes about 10 s of
   CPU, so 10,000 take about 2 h on 14 free cores.
2. Compare each indicator's correlation with past returns on paths and in the real data. Compare path labels with the pipeline's.
3. Write the entry in `spec/decisions.md`.
4. Wire `sd sector-scorecards`: one study for both batches, saved in one shared folder; `check_sizes`; pass each `PanelNull`
   through `panel_jobs` to `run_one`; the report section. Not started.
5. Tests on made-up data, as `tests/test_simulated_markets.py`, for both new modules and the new parts of `validation/panel.py`;
   inject bugs. Not started. Then review, PR.

Helper scripts, not in git: `~/sd-sector-sim/data/handoff/`. `setup.py` (one path and its store) and `check1.py` are check 1;
`mkstudy.py` and `noise.py` time paths. They read a copy of the store from the folder given as first argument.
