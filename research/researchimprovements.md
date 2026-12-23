# Research improvements: how to make Second Derivative produce real results

Started 2026-12-22. A proposal and an evidence file, not a spec: nothing here changes a score, target, hurdle or
frozen threshold until the owner approves it and it gets an entry in `spec/decisions.md`. No holdout data (US
2000-2026, held-out markets) was opened for any of it.

How to read the evidence labels: **[measured]** = run here, method stated; **[your reports]** = from `reports/`;
**[published]** = from a cited source; **[idea]** = untested.

## Part 1. First round: diagnosis and first recommendations

### 1.1 Why so much fails

- **The test has almost no power.** [your reports] `reports/m7_v1.md`: in baskets of the real size the pipeline
  detects 0% of useful indicators, even when 20% are useful. Pooling the discovery markets
  (`reports/m7_pooled_v1.md`) raises that to 2.7% at best. Realised false discovery rate is about 0% against an
  allowed 10%, so the hurdles are far stricter than intended.
- **There is signal in the basket.** [measured, after the fact] Combining each test's published US p-values from
  1950-69, 1970-89 and 1990-99 (Stouffer, weights = square root of years) and applying Benjamini-Hochberg at 10%:
  15 of 140 real tests survive against 0 of 81 placebos. 24% of real tests have a combined p < 0.05, against 5% of
  placebos. This was done after seeing the results, so it is a reason to redesign the test, not to award grades.
- **What survives:** `coppock_curve`, `mood_momentum`, `mood_safe_haven`, `retrace_half`, `follow_through_day`,
  `spx_drawdown`, `cpi_reaccel`, `curve_10y3m` (Correction and Recession), `cape` (Correction and Bear),
  `excess_cape_yield`, `oil_shock`, `distillate_demand`, and `geomagnetic_storms` (a warning against trusting any
  one p-value). 5 of the 15 have a negative Brier skill: they rank weeks but do not beat the base rate as
  probabilities.
- **The best signal is buried.** [your reports] The yield curve predicts recessions with AUC 0.88 and beats the
  base rate (p < 0.001), yet is graded U: it must survive a family of 98 mostly unrelated tests. The 37-member
  recession composite scores 0.58.
- **Evidence is split three ways.** Discovery uses only 1970-1989; the 1990s and 1950-1969 are judged separately.

### 1.2 Combining indicators: what works and what does not

[measured, synthetic markets, 500 worlds] How often a real but weak signal (AUC about 0.57) is detected at the 5% level:

| Tested on | 20 years | 50 years | 74 years |
|---|---|---|---|
| 1 weak indicator | 19% | 35% | 46% |
| Average of 6 weak ones | 29% | 61% | 74% |
| Average of 12 weak ones | 33% | 65% | 79% |
| Those 6 plus 30 useless ones | 16% | 32% | 40% |

So: combine a few inputs chosen in advance for a reason, equally weighted; never pour everything in. Horizon, same
synthetic signal over 20 years: 44% detected at 4 weeks, 33% at 13, 24% at 26, 19% at 52. The synthetic signal acts
at once, which favours short horizons. Continuous targets (depth, volatility) gave no extra power over the label.

### 1.3 First recommendations

1. **Hold `frozen-v1`.** The holdout can be opened once. Opening it now spends it on two graded indicators.
2. **Test on all pre-2000 years together,** with separate false-discovery families per score. The holdout then
   serves as the replication.
3. **Test 5-8 small composites first, then their members.**
4. **Split Correction Risk by horizon:** 1-3 months (volatility, credit stress, trend); 12 months (recession, led by
   the curve); 3 years (credit and valuation excess).
5. **Publish the yield curve's own probability as Recession Risk;** add inputs only if they improve it.
6. **Focus on what is closest to working:** Bottoming, Rebound, 9-day volatility, Portfolio Risk. Bottoming and
   Rebound rest on 10 and 15 events.

### 1.4 First data list

| Data | Why |
|---|---|
| US market and macro history before 1950 ([Goyal-Welch](https://ivo-welch.info/professional/goyal-welch)) | only 4 recessions in 1970-1999 |
| [BIS credit data](https://www.bis.org/publ/qtrpdf/r_qt1303h.htm), 40 economies | fast credit plus asset-price growth: about [40% crisis chance within 3 years against 7% normally](https://alphaarchitect.com/2022/03/14/are-financial-crises-predictable/) |
| [Long-run macro history](https://www.nber.org/research/data/jorda-schularick-taylor-macrohistory), 17 countries | many more crises; terms restrict commercial data providers, check first |
| Industry crashes relative to the market | [run-ups of 100% raised crash odds from 20% to 53%](https://www.nber.org/system/files/working_papers/w23191/w23191.pdf) |
| Volatility pooled across assets | [pooling improved volatility forecasts](https://econpapers.repec.org/RePEc:oup:rfinst:v:31:y:2018:i:7:p:2729-2773.) |

The eight held-out countries (CA, CH, FR, IE, IT, NL, NO, NZ) must be filtered out before international data is loaded.

### 1.5 Faster runs

- **Closed-form surrogate test.** [measured] An AUC is linear in the indicator's ranks. Under random Fourier phases it
  is a sum of independent cosines, whose distribution follows from a product of Bessel J0 functions (one numerical
  integral). One 20-year test: about 98 s (10,000 IAAFT surrogates) to 25 ms. Correlation with the surrogate p-values
  0.999 over 359 cases; on 18,000 useless indicators, 5.2% rejected at 5%, 1.0% at 1%, 0.6% at the tier-A hurdle.
- **Same formula for leave-one-episode-out and pooled markets.** [measured] 15 windows: 0.4 s instead of about 98 s
  each; largest p difference 0.009. Pooled over 8 markets: p 0.340 against 0.332 from 2,000 surrogates.
- **Skip the noise line after a failed hurdle.** [measured] It is about 80% of a scorecard's time before
  leave-one-out, and could not change the grade of 137 of 140 tests.
- **Vectorise the bootstrap** with count matrices: the AUC part ran about 3 times faster.
- Not measured: data loading. The formula must be checked against the real scorecards before it replaces anything.
- Where surrogates stay: [sequential Monte Carlo tests](https://arxiv.org/abs/2401.07365) stop early on clear nulls.

### 1.6 What to skip

- Brute-force searches over all combinations, and hundreds more single indicators:
  [many published predictors stop working](https://sfi.ch/en/publications/a-comprehensive-2022-look-at-the-empirical-performance-of-equity-premium-prediction).
- Complex machine learning for market timing: [one prominent result](https://www.nber.org/papers/w34104) may be
  volatility-timed momentum.
- Paid option chains, for now: their history is too short for pre-2000 training.
