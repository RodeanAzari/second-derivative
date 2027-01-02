# Holdout v1: `frozen-v1`, opened 2027-01-02

Written by hand from `reports/holdout/*.md`, which hold every number. Log: `reports/holdout_log.md` (nine openings, one each).
Window: US weeks from 2000 to the last settled outcome; for the eight held-out markets, their whole history.

**This is a "second look".** The owner had seen all scores' history after 1999 in the web app, and the market events of these
years were known when the indicators and their signs were chosen in 2026. A pass here is weaker evidence than it looks.
Nothing was changed after a result was seen.

## Result by component

| Component | Rule fixed before | Before 2000 | Holdout |
|---|---|---|---|
| `market_scores`: Correction Risk | lower log loss than the base rate and volatility only, p < 0.10 each | not met (AUC 0.47) | **met**: 0.642 against 0.688, p 0.009; AUC 0.74 (0.53-0.85) |
| `market_scores`: Bear Risk | the same | not met (AUC 0.49) | **met**: 0.460 against 0.548, p 0.038; AUC 0.79 (0.48-0.94), 13 spells |
| `recession_curve`: Recession Risk as shown | four conditions | passed | **not passed**: three of four missed |
| `sector_ranking` | three conditions | passed (0.28) | **passed**: rank correlation 0.26, p < 0.001; 0.35, 0.26 and 0.08 by decade |
| `portfolio` | no coverage test rejects after Holm | met | **met**: 32 of 32, but see below |
| `analogs` | 80% range holds 70-90% and its interval contains 80%; beats the base rate, p < 0.10 | neither met | **neither met**: 70.4% (64.9-75.4%); p 0.233 |
| `volatility` | letter: C at most unless both benchmarks are beaten | C, U, U | **U, U, C** (9, 30, 93 days): beats `vol_ewma`, loses to `vol_garch`, in every window |
| `sectors`: Sector Correction Risk | beats three rivals in more than half of 13 sectors | 0 of 13 | **not met**: 0 of 13 |
| `sectors`: indicators | full card only for those that passed in training | none | no grade; 9 of 179 tests have p < 0.05, which is what luck gives |
| `heldout_markets` | reported; no grade depends on it | - | the yield curve ranks falls better than chance in 8 of 8 markets (AUC 0.64, p 0.005); `cpi_reaccel` p 0.036; the other three p > 0.05 |
| `scorecards`: market indicators | - | ten grades of C | **no result: the opening was lost** |

Bottoming and Rebound beat the base rate (p 0.047 and 0.001) but not their one-line rivals (p 0.349 and 0.286), so neither
meets its rule. Positive controls: all found. Negative controls: 6.9% in the sectors and 0 of 10 overseas, about 5% expected.

## How to read the two surprises

**Correction and Bear Risk pass here after failing before 2000.** On 1970-1999 the same score ranked weeks slightly worse than a
coin toss. Reasons for doubt: 29 and 13 separate spells, in few market cycles, so the intervals are wide and Bear Risk's includes
0.5; the members and signs were chosen in 2026 by people who knew 2000-2026; and a score that works in one period of 27 years and
not in the 30 before it has one success in two tries. Reasons it could be real: many members (credit spreads, lending standards,
option volatility) have little or no history before 1990, so the early test was of a thinner score. This run cannot tell which.
The rule for showing a probability (owner, 2026-11-21 and 25) rests on the test before 2000, so **the score stays a percentile.**

**Recession Risk misses.** It did well on the recessions of 2001 and 2007 (log loss 0.166 against 0.382 for 2000-2018) and badly
after: the curve inverted in 2022-2024 and no recession followed within a year, while the chance stood high (0.915 against 0.499
for 2019-2027). Three starts are too few to prove either side; the conditions were fixed in advance and it missed them. By the
owner's decision of 2026-12-30 **its page stops showing a chance.**

## Other weak points

- **Portfolio:** the rule is met, but all-stock portfolios passed the 90% line in 24% of years (6 of 25) and 19% of half-years, not 10%.
  With so few periods the test cannot reject that. The engine does beat volatility scaling (p < 0.01 for every series).
- **Sector ranking:** clearly weaker in the 2020s (0.08). It measures risk order, not return.
- **Volatility:** the 80% ranges miss 24%, 31% and 25% of windows where 20% is meant.

## What went wrong in the run

- **`scorecards` was lost by operator error:** the build session paused the run at 04:05 and that ended it
  (`spec/decisions.md` 2027-01-02). No output of it was written or seen. It can be run again only as `frozen-v2`, a "second look".
- The other four parts ran from 04:12 on a copy of the same data (same snapshot, 2027-01-01 23:30 UTC).
- Every file carries the stamp `9c328f0-dirty`: the only change in the tree was the run's own log and results in `reports/`, which
  the guard allows; it refuses any other.

Information only. Not investment advice.
