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

### 1.7 Corrections to round one, from the second-round reports (2026-12-22)

Found by agents; points 1-4 were **checked in the code and with separate numbers on 2026-12-23** (§1.8). They come before
any new experiment.

1. **The surrogate test looks invalid for price-based Bottoming and Rebound indicators,** and so does the closed form
   of §1.5. Indicator and label come from the same price path. In 32 simulated markets with no skill the test passed
   12 to 25 of them at the 5% level, against about 2 expected (`agent-reports/few-events-statistics.md`). This casts
   doubt on six of the 15 survivors in §1.1: `coppock_curve`, `mood_momentum`, `mood_safe_haven`, `retrace_half`,
   `follow_through_day`, `spx_drawdown`. It also undercuts recommendation 6 of §1.3 (focus on Bottoming and Rebound).
   My size check used indicators unrelated to price, so it could not see this.
2. **On/off flags are ranked by drift** (`agent-reports/indicator-audit.md`). A true `coppock_curve` flag scores AUC
   0.69, not 0.87, with p about 0.0008 against a hurdle of 0.00023: its grade A would not survive.
3. **Recession weeks count as "no recession coming".** Said to cut the recession composite's 1970-89 AUC from 0.82 to
   0.64, so §1.1 is wrong to blame dilution alone for the 0.58.
4. **Industry prices are read about 75 days late,** which weakens every signal built on them.
5. **Composite-first must not be a gate** (§1.3, point 3): it could hide a strong single signal such as the curve.
   Composites chosen after seeing the 15 survivors are contaminated by that choice.

The six reports are in `research/agent-reports/`. Their literature claims rest largely on abstracts and search extracts.

### 1.8 The four faults, checked (2026-12-23)

[measured] Project transforms, labels, discovery window (1970-89) and surrogate test, not a replica. The weekly features
matched the pipeline exactly for five of six indicators; `mood_safe_haven` differs a little (AUC 0.731 against 0.733: the
check ignores the bond yield's one-day delay). Simulated markets keep the real closes to 1949, then draw 1950-1999 from
(a) a stationary bootstrap of real daily returns, mean block 21 days, or (b) a GJR-GARCH with a constant mean. Neither has
any skill to find. 417 markets, 178 (a) and 239 (b).

| Indicator, score | Real AUC | Mean AUC with no skill (a / b) | p against simulated markets (a / b) |
|---|---|---|---|
| `mood_safe_haven`, Bottoming (grade A) | 0.731 | 0.70 / 0.73 | 0.33 / 0.51 |
| `coppock_curve`, Rebound (grade A), as tested | 0.871 | 0.50 / 0.53 | 0.006 / 0.013 |
| the same, true on/off flag | 0.687 | 0.55 / 0.55 | 0.011 / 0.046 |
| `mood_momentum`, Bottoming | 0.803 | 0.77 / 0.81 | 0.35 / 0.57 |
| `spx_drawdown`, Bottoming | 0.737 | 0.69 / 0.72 | 0.30 / 0.47 |
| `retrace_half`, Rebound | 0.798 | 0.64 / 0.64 | 0.07 / 0.12 |
| `follow_through_day`, Rebound, true flag | 0.699 | 0.62 / 0.60 | 0.15 / 0.16 |

1. **Confirmed: the surrogate test is invalid here.** With 199 surrogates it calls `mood_safe_haven` significant at 5% in
   38 of 44 markets with no skill. For `coppock_curve` it is about right (4 of 46).
2. **Confirmed: flags are ranked by drift.** `coppock_curve` falls from 0.871 to 0.687, and its p (0.011 to 0.046) is far
   from the tier-C hurdle of 0.00023. **Neither of the two graded market indicators would keep its grade.**
3. **Confirmed: recession weeks count as "none coming"** (24.5% of 1970-89 negatives). Leaving them out moves the composite from
   0.639 to 0.815, the curve from 0.886 to 0.953, and raises 34 of 37 members.
4. **Confirmed: the 75-day industry lag.** At one day instead, Bottoming AUC in 1970-89 goes from 0.433 to 0.594
   (`avg_correlation`) and 0.446 to 0.703 (`industry_drawdown_breadth`). Both are price-based, so point 1 applies: this
   shows lost information, not skill.
   Not checked: the one sector grade (C, `sector_drawdown_52_week_high`, Sector Bottoming) is price-based too, so point 1
   probably applies to it.
5. **New: the closed form of §1.5 does not hold for Bottoming and Rebound.** Their labels exist only inside episodes; for
   `coppock_curve` it gives 0.013 against the surrogate test's 0.00023. Use it only where every week has a label.

Scripts: `research/simulations/2026-12-improvements/round2/`.

## Part 2. Experiments on data the project already holds but does not use

### 2.1 Design, written and committed before any of it was run (2026-12-22)

**Status:** exploratory, on training data. A pass here earns no grade; it says what to pre-register in test design v2.
**Data:** store rows with `period_date` up to 1999-12-31, exported once; later scripts read only the export. Each
value is used from its `available_at` date (French daily returns: next day, as the live proxies allow). Label windows
must end by 1999-12-31. Weekly grid (last trading day), 1928-1999, S&P 500 closes. Features become expanding
percentiles (at least 104 weeks). Every test run is counted and reported, including failures.

**Wave A, single signals (sign fixed now; + means higher = more risk).** Known: `vol` EWMA volatility (+); `dd` depth
below the 52-week high (+); `trend` price against its 200-day average (-); `dfy` Baa-Aaa (+); `dfy6` its 6-month change
(+); `tms` term spread (-); `tbl12` 12-month change in the bill rate (+); `cape` (+); `ntis` net equity issuance (+);
`infl12` (+); `gpr` (+). From the 49 industries: `breadth` share below their 200-day average (+); `corr` mean pairwise
correlation, 63 days (+); `absorb` share of variance in the first factor, 126 days (+); `disp` dispersion of 63-day
returns (+); `banks` 6-month bank return minus market (-); `runup` largest 2-year industry gain net of market (+);
`defens` 3-month defensive minus cyclical return (+). From other sciences: `hawkes` decayed count of days below -2
sigma, half-life 21 days (+, seismology); `slowing` rise over a year in the lag-1 autocorrelation of the detrended
log price (+, ecology); `permen` permutation entropy of daily returns, order 4, 250 days (-, information theory);
`tail` Hill index of pooled industry losses over 21 days (+, extreme value theory); `semi` downside share of 63-day
variance (+). Placebos: geomagnetic Ap, Central Park temperature anomaly, 10 random AR(1) series.
**Targets:** S&P 500 falls 10% within 21, 63 and 252 trading days, and 20% within 252. **Statistic:** AUC with the closed-form
random-phase p (§1.5); Benjamini-Hochberg at 10% over all real tests.

**Wave B, fixed composites (equal weights of percentiles).** Stress = vol, dd, dfy6, breadth. Fragility = cape, ntis,
runup. Policy = tms, tbl12, infl12. Contagion = corr, hawkes, tail, absorb. All = Stress, Fragility, Policy.
StressxFragility = product. Value beyond volatility: logit refitted each January, 1945-1999 scored, on vol alone and
on vol plus the composite; log loss, one-sided HAC Diebold-Mariano.

**Wave C, dip triage (one row per event, so no overlapping labels).** A dip starts at the first close 5% below the
running peak and ends at -10% (escalated) or a new high (recovered); after an escalation, tracking restarts once price
is 10% above the low. The same from -10% to -20%. Features on the start day: Wave A and B signals and `speed`
(trading days from peak, fewer = +). AUC with a permutation p; logit walk-forward after the first 40% of events against the
expanding base rate, for vol, Stress, Fragility, Policy, and all three.

**Wave D, industry risk ranking.** Month-ends 1931-1999, 49 industries. Targets: worst fall over the next 63 and 252
days, absolute and relative to the market. Predictors: own 252-day volatility, beta, 2-year run-up, 12-1 momentum,
current relative drawdown. Mean monthly rank correlation with Newey-West t; share of industries falling 20% relative to the
market within a year, top against bottom fifth.

**Wave E, recessions with a century of data.** Months 1922-1999 outside recessions; label = NBER start within 12
months. Predictors: tms (-), dfy6 (+), S&P 500 6-month return (-), tbl12 (+), INDPRO 6-month growth as first available (-).
R3 = mean percentile of tms, dfy6 and stock return. AUC by era; walk-forward logit from 1950 for the curve, R3 and both.

**Wave F, volatility.** Log realised variance of the market over the next 21 and 63 days, weekly, 1945-1999 scored,
refitted each January. HAR on own 5-, 21- and 252-day variance; the same with coefficients pooled over the 49
industries; plus mean industry variance; plus drawdown; and the equal average of the four. QLIKE against EWMA and HAR, one-sided
Diebold-Mariano.

**Known before the run (added 2026-12-22; nothing above was changed and nothing had been run):** (1) An agent has
already counted dip outcomes for 1950-99 (17 of 47 dips of 5% reached 10%), so Wave C is partly previewed. (2) After
§1.7 point 1, a p-value for a price-based signal in Waves A-C needs a second null: simulated markets with no
predictability, same rules. Write that amendment here and commit it before running.

**Amendment: the second null (2026-12-23, written and committed before any wave was run).**
- *Price-based signals:* `vol`, `dd`, `trend`, `cape`, `hawkes`, `slowing`, `permen`, `semi`, every industry signal, and every
  composite holding one of them. The others (`dfy`, `dfy6`, `tms`, `tbl12`, `ntis`, `infl12`, `gpr`, placebos) are external.
- *Null B, no predictability:* days of 1928-1999 redrawn by a stationary bootstrap, mean block 21 days, the S&P 500 and all 49
  industries together. *Null G, volatility clustering only:* each day's returns divided by a GJR-GARCH volatility of the S&P 500
  (0.04, 0.07, 0.915), days redrawn one by one, multiplied by a simulated volatility. Both keep the mean return. Signals and
  labels are recomputed on each path; external series and CAPE's earnings keep their real values.
- *p-value:* the share of paths whose AUC reaches the real one, with the project's tail fit when fewer than 10 do. At least
  300 paths per null. For a price-based signal the p-value entering Benjamini-Hochberg is the larger of the random-phase p and
  the Null B p. The Null G p is reported beside it and answers a different question: is there more than volatility clustering?
- *Wave C:* the same paths, dips found by the same rules; external features keep the permutation p.
- *Waves D-F* compare forecasts or ranks and keep their own tests.
- *Fixed readings:* daily signals need a full window; industry returns count from the next trading day; percentiles use weekly
  values. Any other choice the text leaves open is listed with the results.

### 2.2 Results (2026-12-23)

[measured] Null B: 1,048 paths. Null G: 680 paths. Every test of waves A-C is in `round2/waveAB.csv` and `round2/waveC.csv`.

| Wave | Tests | Pass at 10% false discovery | Reading |
|---|---|---|---|
| A, single signals | 92 | **0** (best q 0.17) | drawdown, breadth, trend and volatility lead at 21-63 days |
| B, composites, AUC | 24 | **0** (best q 0.22) | Stress at 21-63 days and All at 252 days come closest |
| B, composite added to volatility | 24 | **0** | Stress at 21 days p = 0.008, about 0.19 after correction |
| C, dip triage | 60 | **0** (best q 0.99) | nothing separates dips that deepen from dips that recover |
| C, walk-forward models | 10 | **0** | best p = 0.049 (three composites, 39 dips from -10%) |
| D, industry risk ranking | 20 | not corrected; t up to 31 | **own volatility and current drawdown rank industries' later falls** |
| E, recessions | 3 models | not corrected | **the curve beats the base rate (p = 0.002); nothing improves on it** |
| F, volatility | 5 models, 2 horizons | not corrected | **HAR beats EWMA (p < 0.005); no addition beats HAR** |

**A and B.** The leaders show no more than volatility clustering: against Null G no signal has p below 0.05 (`dd` 0.41, `breadth`
0.61 and `vol` 0.94 at 21 days). Separation fades with the horizon: volatility has AUC 0.73 at 21 days, 0.64 at 63 and
0.57 at 252. The project's headline target sits at the weak end. The signals from other sciences and `cape` showed nothing.

**C.** 166 dips of 5% since 1928, 80 of which reached 10%; 65 dips of 10%, 30 of which reached 20%. Plain historical odds are the
honest forecast once a dip starts.

**D.** Mean monthly rank correlation with the worst fall relative to the market over the next year: volatility 0.26 (t 10.8), relative
drawdown 0.25 (t 16.0), beta 0.11, momentum -0.14, run-up -0.11. Volatility's is positive in every decade (0.11 to 0.38). 30% of the
most volatile fifth fell 20% against the market within a year, against 6% of the least volatile fifth. **The run-up sign was
wrong:** past winners fell less. That does not test the published claim, which is about run-ups of 100% or more.

**E.** 14 recession starts, 737 months outside recessions. AUC of the curve: 0.73 (1922-49), 0.74 (1950-69), 0.94 (1970-99). Walk-forward
log loss 1950-99: base rate 0.506, curve 0.398, three-part average 0.408, both 0.398.

**F.** QLIKE at 21 days: EWMA 0.295, HAR 0.259, HAR with industry variance or drawdown 0.260, pooled 0.264, average 0.260. At 63 days: 0.326
against 0.231 for HAR, and nothing better. EWMA and HAR are the only comparison; option prices are not in this test.

**Limits.** Exploratory, on training data. The placebos: 8 of 48 tests had p < 0.05, all from 3 of 12 series, one at p < 0.001. Checked on
419 more useless series, the random-phase test rejected 1-8% at the 5% level and none at 0.1%, so this looks like luck.
**Choices the design left open:** 41 industries with full history in waves A-C and F; EWMA decay 0.94; drawdown and
percentile windows of 252 days and all history; first factor of the correlation matrix; `slowing` detrended by a 50-day average;
defensive = Food, Beer, Smoke, Hshld, Drugs, Util; cyclical = Autos, Steel, Mach, BldMt, Cnstr, ElcEq, Txtls; a light ridge in every logit.

## Part 3. What to do, ranked (2026-12-23)

**Conclusion.** The project tests most hard at what is least forecastable: a 10% fall within 12 months. On 72 years of data, no signal or
composite tried here gets there. Four things do hold up: which industries are riskier, the yield curve for recessions, the size
of moves over 1-3 months, and plain historical odds. Build the product on those.

| # | Change | Evidence | Needs |
|---|---|---|---|
| 1 | **Repair the test** (below) and regrade | §1.8, measured | owner's yes: grades change |
| 2 | **Recession Risk from the curve alone,** recession weeks left out of the label | wave E; §1.8 point 3 | owner's yes: target and score |
| 3 | **Sector risk ranking:** which sectors tend to fall most, from volatility and current drawdown | wave D | new score; pre-register for the 15 sectors |
| 4 | **Horizon ladder:** 1-3 months from volatility, 12 months from the curve, no 12-month correction forecast beyond its base rate | waves A, B, E | owner's yes: headline target |
| 5 | **Dip tracker:** historical odds and recovery times from -5%, no signal | wave C | small; display only |
| 6 | **Loss budget** in Portfolio Risk, after widening the equity tails that are known to be too narrow | `reports/phase3c_gate.md` | tail fix, then its gate again |
| 7 | **Volatility: keep the simple models.** One last pre-registered try: an equal average of a few single-signal forecasts | wave F; `agent-reports/cross-section.md` | none until 1 is done |
| 8 | **Public score sheet** of every logged forecast against a naive rule | few products checked publish one | the live log |
| 9 | **Longer history for existing indicators:** policy uncertainty from 1900, vacancies from 1919, utility output from 1939, broker margin from 1945, auction yields from 1979 | `agent-reports/data-sources.md` | free; licence checks |

**Repair the test, in this order.** Each is its own pull request with a regression test that fails on today's code.
1. Null: for an indicator built from the target's own price, compare with simulated markets. Keep surrogates for the rest.
2. Flags: test on/off indicators as 0/1. Test: a constant "off" stretch must score AUC 0.5.
3. Recession label: unknown while a recession is under way.
4. False-discovery families per score; all pre-2000 years in one test (§1.3 point 2).
5. Industry lag: one day only if a same-day live source exists; otherwise leave it, or backtest and live would differ.
6. Rerun the power study on the repaired test, then the scorecards. Expect no graded Bottoming or Rebound indicator.

**Stop:** more single indicators for the 12-month score; early-warning signals from other sciences; combinations picked by search.

**Freeze.** Keep `frozen-v1` on hold. Both graded indicators fail the corrected test, so opening the holdout now would spend
it on nothing.
