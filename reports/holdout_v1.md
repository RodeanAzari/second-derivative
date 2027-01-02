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
| `sectors`: indicators | full card only for those that passed in training | none | no grade; 3 of 77 indicators have p < 0.05, which is what luck gives |
| `heldout_markets` | reported; no grade depends on it | - | the yield curve ranks falls above a coin toss in 8 of 8 markets, with p < 0.05 in 4 (pooled AUC 0.64, p 0.005); `cpi_reaccel` p 0.036; the other three p > 0.05 |
| `scorecards`: market indicators | - | ten grades of C | **no result: the opening was lost** |

Bottoming and Rebound beat the base rate (p 0.047 and 0.001) but not their one-line rivals (p 0.349 and 0.286), so neither
meets its rule. Positive controls: all found. Negative controls: 6.9% in the sectors and 0 of 10 overseas, about 5% expected.

## How to read the two surprises

**Correction and Bear Risk pass here after failing before 2000.** The same score, from the same 22 members, ranked weeks no better
than a coin toss in 1970-1999: AUC 0.47 for Correction and 0.49 for Bear, and 0.47 and 0.60 in the 1990s alone. An audit of the
code found no look-ahead that would flatter the result, and without the four members marked as a look-ahead risk it is the same
(0.74, 0.79). So the ranking did work in these years, and did not in the 30 before. Reasons for caution:

- 29 and 13 separate spells in few market cycles: wide intervals, and Bear Risk's includes 0.5. The p-values rest on overlapping
  12-month outcomes and are probably too small.
- The members and their signs were chosen in 2026 by people who knew 2000-2026.
- The volatility-only rival never used its feature, so it is the base rate again, and the gate was one condition, not two.
- That base rate was frozen before 2000 at about 31% and 9%; falls then came more often (40% and 20%). Against a constant at the
  real rate the margin shrinks from 0.046 to 0.030 for Correction and from 0.088 to 0.033 for Bear (worked out from the losses above).
- One-line rules reach AUC 0.59-0.69 in the same weeks.

Read it as **not stable from one period to the next**, not as proven skill. The specification shows both as a percentile, "never as
a probability" (`spec/07-scores.md`, owner 2026-11-21), and says nothing of a pass here. Changing that is the owner's choice and a
new version.

**Recession Risk misses.** It did well on the recessions of 2001 and 2007 (log loss 0.166 against 0.382 for 2000-2018) and badly
after: the curve inverted in 2022-2024, the chance stood high, and no recession followed within a year (log loss 0.915 against
0.499 for 2019-2027). It still ranks weeks well (AUC 0.90, 0.65-1.00); what fails is the size of the chance. Three starts are too few to prove either side; the conditions were fixed in advance and it missed them. By the
owner's decision of 2026-12-30 **its page stops showing a chance.**

## Other weak points

- **Portfolio:** the rule is met, but all-stock portfolios passed the 90% line in 24% of years (6 of 25) and 19% of half-years, not 10%.
  On their own those one-year tests reject (p 0.043); only the correction for 32 tests keeps them from it, as before 2000. The engine does beat volatility scaling (p < 0.01 for every series).
- **Sector ranking:** clearly weaker in the 2020s (0.08, where the fall from the high alone gives 0.16); volatility alone does nearly
  as well over all years (0.23). It measures risk order, not return.
- **Volatility:** the 80% ranges miss 24%, 31% and 25% of windows where 20% is meant.

## What went wrong in the run

- **`scorecards` was lost by operator error:** the build session paused the run at 04:05 and that ended it
  (`spec/decisions.md` 2027-01-02). No output of it was written or seen. It can be run again only as `frozen-v2`, a "second look".
- The other four parts ran from 04:12 on a copy of the same data (same file, same snapshot, 2027-01-01 23:30 UTC). The owner was told, not asked again:
  the yes covered all nine. That set-up was rehearsed on three of the four parts, not on `sectors`.
- Every file carries the stamp `9c328f0-dirty`: the only change in the tree was the run's own log and results in `reports/`, which
  the guard allows; it refuses any other.

Information only. Not investment advice.
