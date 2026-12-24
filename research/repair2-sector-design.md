# Repair 2 for the sector cards: draft design (2026-12-24)

**A draft, not a pre-registration.** Nothing is built or run. The final version goes in `spec/decisions.md` before any code
runs on real cards. Known beforehand: the surrogate p of every sector card (`reports/sector_scorecards_v1.csv`, `_v2.csv`).
Four passed their hurdle: `sector_drawdown_52_week_high` x Bottoming (p 0.0002, the only grade, C) and
`dividend_yield_vs_market` x Relative Opportunity, Relative Risk and Long-run Opportunity (p 0.002-0.004, all grade U).

## Which cards
The 20 indicators that read the `sector` provider: 16 generic (`sg__*`) and 4 for one sector (relative valuation of
healthcare, staples and utilities; `precious_miners__miners_gold_ratio`). Every sector label comes from the same industry
returns. The other sector-specific indicators (rates, dollar, housing, ...) hold no sector price: surrogate p alone. All are
tier A or B, so 10,000 paths. Controls keep the surrogate p, as in the market design.

## Paths
The industries and market factors `backtest/simulated.py` already draws (`industries(path)`: real to 1949, then whole days
redrawn). Sector labels are cut at 1999-12-31, so nothing after the grid end is needed. Then, on the path:
- **Ex-dividend industry price, month by month:** real dividends in dollars stay real, as for CAPE. A month's dividend yield is
  the real one (with minus without dividends) times the real over the simulated ex-dividend price at the month's start; the
  ex-dividend return is the simulated total return minus that yield.
- **Average firm size:** the real one times the simulated over the real ex-dividend price. Firm counts stay real. Industry
  weights, market-value shares and dividend yield follow; net issuance of a single industry then equals the real one.
- **BE/ME:** book equity stays real, so BE/ME is the real one times the real over the simulated price at the end of December.
- **Gold** (`miners_gold_ratio`) stays real. To decide: it is a price, but no label is made from it.
- Sector and market levels, labels, early-warning weeks and flags: the project's own functions (`sectors/history.py`,
  `sectors/inputs.py`, `sectors/labels.py`, `sector_scorecards.sector_inputs`) on these inputs.

## Reading a path
Reuse `features.read_weekly` with the real publication times read from the store, not a fixed lag: repair 5 will change the
industry lag. `bsadf` reads the month in progress, so its value changes within the month and it needs its own rule (the
completed months plus the latest day). `miners_gold_ratio` mixes two delays and is replayed today.

## Statistic
As `validation/panel.py`: the event-weighted mean of the sectors' AUCs on month-end weeks. Samples: discovery, 1990s, before
1970, and each leave-one-episode-out window (127 windows touch discovery). A window changes one sector only, so keep each
sector's AUC and event count per path and recompute that sector alone. Hurdle, replication and leave-one-out p = the larger
of surrogate and simulated p; noise line from the first 200 paths; check 2 as for the market cards.

## Cost, measured on real data, one core
Labels 0.08 s per sector (1.0 s for 13). Transforms 0.001-0.03 s per sector, except `vol_paradox` 0.5 s (6-7 s for 13 sectors:
group the dates by chain length first). `read_weekly` 0.1-0.6 s per sector is far too slow for 10,000 paths: precompute the
positions (the same on every path) and rank month-end weeks only, all weeks just for the 200 noise paths. Time a pilot
before fixing the path count.

## Lessons from the market cards
- Check every real input kept beside a simulated price: if the market moves it, it must move too (margin debt did). Compare
  each indicator's correlation with past returns on paths and in the real data.
- Check 2 cannot see a wrong path: it compares paths with paths. Check 1 (the pipeline reading a path from a scratch store) and
  the correlations can.
- Work on a copy of the store; key saved chunks with `simulated_run.study_key`.
