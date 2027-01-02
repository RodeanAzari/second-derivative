# Second Derivative spec: Backtesting, validation standard, testing methodology and Accuracy Score

Part of the master plan in `CLAUDE.md`. Section numbers are global: "§9c" means section 9c wherever it lives (map in `docs/buildplan.md` §0).

## 10. Backtesting and validation

### Labels (labels may use future data; features may not)
- **CRS (Correction Risk):** max S&P 500 drawdown from the as-of close over the next 12 months ≥10%, OR max Nasdaq Composite drawdown ≥15% (label = 1 if either). Use closing prices for the label; record intraday lows separately for §9c.
- **BRS (Bear Risk):** same, with S&P ≥20% OR Nasdaq ≥30%. Every BRS positive is also a CRS positive.
- **Sector CRS / Relative Risk / BTS / RBS:** see §9b.
- **RRS:** NBER recession starts within 12 months (`USREC` transitions). Weeks inside a recession have no label: they are neither positive nor negative (owner, 2026-12-23).
- **Drawdown episode (the grading set for BTS and RBS):** from the first close ≥10% below the running high until the earlier of (a) a close back at that high or (b) 12 months after the episode's lowest close. The running high is the all-time high (the event library's primary episodes, §9), so a decline inside an unrecovered bear market (for example 1976–78 inside 1973–80) is not a separate episode. An episode whose low is not settled (no close back at the high yet) carries no label (`backtest/labels.py`). BTS and RBS are computed every day but graded only on days inside an episode.
- **BTS:** inside an episode, the episode's lowest close occurs within the next 63 trading days or occurred within the past 10.
- **RBS:** inside an episode, the lowest close is already behind (no lower close in the next 12 months) **and** the S&P 500 is higher 6 and 12 months later. This matches §1 and replaces the earlier "12-month return above 10%" wording.
- **Grid:** scores are computed daily; all grading uses the weekly grid (§10c.2). Before 1971 (no Nasdaq Composite) CRS and BRS labels use the S&P 500 alone.

### Protocol
1. Point-in-time data only (§5).
2. Train, tune and select on pre-2000 data only: US 1970–1999 (1950–1999 for the analog engine, leave-one-episode-out), earlier US history where it exists, and the discovery markets (§10c.3).
3. Phase gates before phase 4 use purged walk-forward and CPCV results on that pre-2000 data (§10c.3). The holdout stays closed.
4. Phase 4: freeze everything (`git tag frozen-v1`, hash in `reports/`), then open the holdout once: US 2000–2026 and the held-out markets, day by day through the same code path. Report everything, including failures, and log the opening (§2 rule 3).
5. A walk-forward over the full history (refit each January on all earlier data, score the next 12 months) is reported beside the holdout result as a robustness check.
6. **Production model.** The frozen *procedure* (signs, parameter menus, hurdles, weight rules, score formulas) is then refitted on all data up to launch: `production-v1`. Indicators whose history starts after 2000 can earn a training grade at this point (CPCV on their own history); their out-of-sample record is live-only and labelled so. The site shows `frozen-v1`'s holdout result as the historical test of the method and `production-v1`'s live record as the test of the running model.
7. Live from launch: append-only log. One scheduled refit each January (`production-vN`). Weights, grades and thresholds change only at a refit, never in between, except dropping an indicator whose data source has died (logged in the changelog).

### Headline event set
1973–74 (−48%, recession), 1980–82 (−27%, recession), 1987 (−34%), 1990 (−20%, recession), 1998 (−19%), 2000–02 (−49%, recession), 2007–09 (−57%, recession), 2010 (−16%), 2011 (−19%), 2015–16 (−14%), Feb 2018 (−10%), Q4 2018 (−20%), 2020 (−34%, recession), 2022 (−25%), Jul–Oct 2023 (−10%), 2025 (−19%), 2026 AI correction (live). With the 10% S&P / 15% Nasdaq target, every 10%+ S&P decline and every 15%+ Nasdaq-only decline is a positive event; generate the full list from prices. **Checked against prices (2026-11-18, `reports/events_v0.md`): every depth above is within 0.5 points of the measured S&P 500 close-to-close decline; 2010 (−16.0%) and 2011 (−19.4%) are declines inside the 2007–2013 primary episode. The 2026 decline is not yet a positive event: S&P 500 −9.1% and Nasdaq −13.2% (January–March 2026), and −6.1% / −11.9% from the October 2026 high as of 2026-11-17.** Report results per tier for the full library.

### Metrics (per score; per tier and phase for analogs)
Hit rate; lead time (months before peak/low); false alarm rate (warning with no event in 12m); time in alarm; Brier score + calibration plot; AUC; bottom accuracy (days/% from actual low; 6/12m forward return); analog range coverage (50% range should contain outcome ~50%, 80% ~80%); median timing error; size error; tier accuracy.

### Baselines (must beat to pass)
| Score | Baselines |
|---|---|
| Correction Risk, Bear Risk | base rate (expanding historical frequency); **volatility-only estimate** (`vol_touch_prob`: chance of touching −10% / −20% from VIX, or EWMA realised volatility before 1990); **drawdown state** (already 5%+ below the high); 200-day MA rule; Baa−10Y spread alone |
| Recession Risk | base rate; yield curve alone; NY Fed yield-curve recession probability |
| Bottoming | base rate inside episodes; drawdown depth alone; VIX level alone |
| Rebound | base rate inside episodes; **time since the low** (`weeks_since_low`); 200-day reclaim alone |
| Analog forecasts | all past episodes equally weighted (base-rate timing and size) |
| Sector scores | sector base rate; sector 200-day rule; market Correction Risk × sector beta |
| Volatility forecast (§20) | last window's realised volatility; EWMA (λ = 0.94); GJR-GARCH; **implied volatility with its average premium removed** (`vol_implied`), which is the one that matters |

Comparison on log loss and Brier score with the Diebold-Mariano test (§10b.3). Buy-and-hold is reported for context only: the product is not a trading rule.

### Robustness
Drop one category at a time; shift thresholds ±10%; test on Nasdaq, MSCI World, KOSPI without retuning. Collapse under small changes = overfit.

### Success target (stated in advance)
CRS crosses warning ahead of most test-period 10%+ declines with median lead 3–9 months; BRS is elevated (above its own warning level) ahead of every 20%+ bear market except sudden shocks; false alarm rate < 1/3; Brier score clearly below the base-rate forecast (important now that the base rate is high); calibration near diagonal. Calling 1987 and 2020 ahead is not expected. **Added 2026-11-10:** Correction and Bear Risk must also beat the volatility-only estimate on log loss. If they cannot, the composite adds nothing beyond volatility and the kill criteria in §13 apply.

---

## 10b. Quant validation standard: every indicator and every metric

**Owner requirement (2026-11-08):** every indicator and every metric on the site must be backtested and carry an accuracy score. A user must be able to click any of them and see its accuracy, the data behind it, an in-depth explanation and its track record in past events. The standard is what a quantitative trading firm would accept: out-of-sample, point-in-time, statistically tested, corrected for multiple testing and overfitting, and reproducible.

**Scope (nothing is exempt):** every indicator (market, sector-generic, sector-specific); every category score; Correction Risk, Bear Risk, Recession Risk, Bottoming, Rebound; every sector score; the regime state; every alert rule; every analog-engine output; every Portfolio Risk output (§9c).

### 1. Targets: what each object is tested against
| Object | Binary target(s) | Continuous target(s) | Horizons |
|---|---|---|---|
| Indicator | the label of every score it feeds (§10, §9b), with its fixed sign | forward max drawdown and forward return of the S&P 500 (or its sector) | 1, 3, 6, 12, 24 months |
| Category / headline / sector score | its own label | forward max drawdown, forward return | as defined (12m) plus 3 and 6m |
| Regime state | — | forward return and drawdown distribution per state; state persistence | 3, 6, 12m |
| Alert rule | target event within the alert's window (precision), lead time | — | per rule |
| Analog forecast | P(further −10% / −20%) outcomes | realised timing and depth vs predicted distribution | 6, 12m |
| Portfolio Risk output | liquidation event vs predicted probability | realised portfolio max drawdown vs predicted quantiles | 1, 3, 6, 12m |

### 2. Samples
- Three samples, always reported side by side and never blended into one number: **training** (pre-2000 data: the discovery samples of §10c.3), **frozen out-of-sample** (US 2000–2026 plus the held-out markets of §10c.3, opened once, in phase 4: §2 rule 3), **live** (since launch, from the append-only log).
- Report the **number of independent events** (episodes), not the number of days. Daily observations with 12-month horizons overlap heavily; daily "n" overstates evidence.

### 3. Metrics (each target × horizon × sample)
| Family | Metrics | Notes |
|---|---|---|
| Discrimination | ROC AUC with 95% CI; precision, recall, F1 at the frozen warning threshold; event hit rate (warned within the lead window before the peak); false-alarm rate per signal; lead time (median, IQR) | CIs by stationary block bootstrap (Politis & Romano 1994), mean block length ≈ horizon |
| Probability accuracy | Brier score; **Brier skill score vs base rate** (BSS = 1 − Brier/Brier_base); log loss; reliability diagram; expected calibration error; calibration slope and intercept | For every score that is shown as a probability |
| Continuous predictive power | Spearman information coefficient (IC) vs forward drawdown and return; t-stat with Newey-West HAC errors (lag = h − 1); IC decay across horizons; quintile conditional distributions with a monotonicity test (Patton & Timmermann 2010); out-of-sample R² vs the historical mean (Campbell & Thompson 2008) with the Clark-West (2007) test | Overlap-robust inference only |
| Event study | indicator and price paths from 104 weeks before to 52 weeks after each episode peak and trough; median and dispersion | Feeds the track-record view |
| Forecast comparison | Diebold-Mariano test with Harvey-Leybourne-Newbold correction vs each baseline (§10) | Score must beat baselines, not just be "significant" |
| Distribution forecasts (analogs, portfolio) | coverage of 50/80/90% intervals; PIT histogram uniformity; CRPS; pinball (quantile) loss; for VaR/drawdown-at-risk: Kupiec proportion-of-failures and Christoffersen independence / conditional-coverage tests | |
| Marginal value | drop-one change in log loss and AUC of the composite; Shapley decomposition of skill across indicators | Training data only |

### 4. Guarding against false discovery and overfitting
- **Multiple testing.** ~150 indicators × several scores × 5 horizons means many tests. Control the false discovery rate with Benjamini-Hochberg, and Benjamini-Yekutieli where tests are dependent, at q = 0.10; show raw and adjusted p-values. Apply the Harvey, Liu & Zhu (2016) hurdle (|t| ≥ 3.0) for the top grade.
- **Backtest overfitting.** Keep a **trial log** of every variant tried (windows, thresholds, weights). For anything tuned, report the probability of backtest overfitting from combinatorially symmetric cross-validation (Bailey, Borwein, López de Prado & Zhu 2017). For any return-based strategy metric, report the Deflated Sharpe Ratio (Bailey & López de Prado 2014) using the trial count.
- **Placebo tests.** Random-date signals, time-shifted (lagged and led) indicators and permuted event dates; real skill must clearly beat them.
- **Look-ahead audit.** Recompute with latest-revised data and compare with first-release (ALFRED) results; publish the gap as "revision bias".
- **Selection rule (critical).** Indicator inclusion, weights and thresholds may use **training-period** results only. Out-of-sample and live scorecards are reported, never used to choose. Any change after seeing OOS results creates a new frozen version (`frozen-v2`); earlier results stay published.

### 5. Stability and robustness (per object)
Sub-periods by decade and by regime; rolling 10-year IC; sign consistency; Bai-Perron structural-break test on the IC series; parameter-sensitivity grid (window ±25%, threshold ±10%) shown as a heatmap that must be smooth, not a lone peak; replication on other markets and sector panels (Nasdaq, MSCI World, TSX, KOSPI, sector indices) without retuning.

### 6. Accuracy grade (rules frozen before the OOS run)
Each object gets a **training grade** (decides whether and how much it is used) and an **out-of-sample grade** (the headline shown to users), plus a live grade once enough live events exist.

Grades (A proven, B supported, C weak, U unproven) come from the **Accuracy Score (0–100) and gates in §10c.7**. The AUC-threshold table that stood here until 2026-11-08 is withdrawn.

Use in scores (by **training** grade): A and B at normal weight; C capped at half its prior weight; U weight 0, shown only as "context, unproven". Many short-history or press-sourced inputs (AI capex ratios, GPU rental prices, CDS levels from press, policy event flags) will start as U or C; they stay visible for context but cannot move a score until they earn a grade.

### 7. What every indicator and metric page must show
1. **Headline:** out-of-sample Accuracy Score and grade (§10c.7), training score and grade, the five score parts and the noise line, plus one plain sentence ("Warned before 8 of 11 declines; 3 false alarms; AUC 0.74 (0.66–0.81)").
2. **Scorecard table:** every metric from §3 by sample (training / OOS / live) and horizon, with CIs and number of events.
3. **Charts:** ROC curve, reliability diagram, IC by horizon, quintile forward drawdown/return bars, rolling IC, parameter-sensitivity heatmap, event-study average path.
4. **Track record:** every past event (date, reading, warned or not, lead, what followed) and every false alarm, newest first.
5. **Explanation:** the economic mechanism, why it should work, the research behind it (with citations), known failure modes and the episodes where it failed.
6. **Formula:** exact mathematical definition (rendered maths) and transform parameters.
7. **Data lineage:** source, series ID, vintage handling, publication lag, history start, licence, last update, code version hash, data snapshot ID; download of the series where the licence allows.
8. **Statistical notes:** tests used, adjustments (FDR, HAC, bootstrap settings), number of variants tried.

Score pages (screen 2), sector pages, analog outputs and Portfolio Risk outputs use the same structure (Portfolio Risk via a "How accurate is this?" panel). Design reference: `design/IndicatorDetail.dc.html`.

### 8. Implementation
- Module `src/second_derivative/validation/`: `metrics.py` (AUC, Brier, BSS, log loss, ECE, IC, HAC t-stats), `bootstrap.py` (stationary bootstrap), `tests.py` (Clark-West, Diebold-Mariano-HLN, Patton-Timmermann, Kupiec, Christoffersen, BH/BY, PBO via CSCV, Deflated Sharpe), `events.py` (event studies, track records), `grade.py`, `report.py`, plus the §10c.11 modules (`montecarlo.py`, `surrogates.py`, `cv.py`, `score.py`, `power_study.py`, `compare.py`).
- Libraries: SciPy; statsmodels (HAC covariance, `multipletests`); `arch` (StationaryBootstrap); scikit-learn (ROC, calibration curves); `properscoring` or own code for CRPS. Verify versions at build time.
- Tables: `scorecards(object_id, object_type, version, sample, target, horizon, metric, value, ci_low, ci_high, n_events, code_version, data_snapshot, computed_at)`, `scorecard_events(object_id, event_id, signal_date, reading, warned, lead_days, outcome)`, `trial_log(object_id, variant_id, params, created_at)`.
- Every metric function is unit-tested against hand-computed fixtures and synthetic data with known answers; a simulation test checks that bootstrap 95% intervals cover the true value about 95% of the time.
- Training and OOS scorecards are immutable per frozen version; live scorecards refresh nightly.
- **Gate rule:** no indicator, score or metric is shown on the site, and no phase passes its gate, without a complete scorecard. Build the validation module in phase 1.

### 9. Honest limits (state on the How it works page)
Rare events mean wide error bars: with ~11 out-of-sample corrections and ~5 bear markets, confidence intervals are wide, and no indicator is "confirmed" in an absolute sense. Grades are re-evaluated as live data accumulates and may go down.

### 10. Large-basket discovery protocol (owner decision 2026-11-08)
The owner wants the largest possible candidate basket, including unconventional and implausible indicators and combinations, on the view that every one will be tested and only survivors are used. That is sound **only with the rules below**: with ~25 training events, testing thousands of candidates produces many false "winners" by chance (at a 5% threshold, 3,000 tests give ~150 lucky passes) and the multiple-testing correction then makes real but modest signals hard to detect. The rules keep false discoveries controlled while still letting overlooked signals surface.

**a) Pre-register every candidate before it is tested.** Each YAML gets `tier`, `family`, a one-line `hypothesis` (mechanism and expected sign, or "no clear mechanism"), and fixed parameters chosen from a small menu (windows 13/26/52 weeks; thresholds = top/bottom quintile or decile by expanding percentile). Nothing is tuned after seeing results; every variant goes in the trial log.

**b) Tiers have rising hurdles,** and all of them share one false-discovery family: Benjamini-Hochberg at q < 0.10 runs over every tested indicator × score of the market run and both sector batches together (owner, `spec/decisions.md` 2026-12-28; the power study `reports/m7_v3.md` found 5 to 6% of finds false, where a family per tier and score gave 6 to 21%). Controls stay apart. The three runs save their p-values per code version (`backtest/family.py`), and none writes its report before all three exist. Every year before 2000 is in the discovery test, so the replication asked for below can only come from the holdout.

| Tier | What | Discovery hurdle (training) | Extra requirement | Minimum grade to get weight |
|---|---|---|---|---|
| A | Published evidence of predictive power | FDR q < 0.10 over all tests, HAC \|t\| ≥ 2.5 | — | C (half weight) |
| B | Plausible mechanism, limited evidence | q < 0.10, \|t\| ≥ 3.0 | replicate in one independent sample | C (half weight) |
| C | Wild / no clear mechanism | q < 0.10, \|t\| ≥ 3.5 | replicate in **two** independent samples; placebo test at 1% level | B |
| P | Pairs and combinations | q < 0.10, \|t\| ≥ 3.5, and the combination must beat each component alone (likelihood-ratio or ΔAUC test) | replicate in one independent sample | B |
| M | Meta-indicators built from other indicators | as tier B | built only from indicators graded on training data | C |

**c) Get more events without touching the frozen test.** **Discovery** = US 1950–1999 plus the discovery half of the developed markets before 2000 (randomly split before testing, §10c.3) and sector panels 1950–1999, all in one test. **Replication** = the **frozen out-of-sample test, US 2000–2026 plus the held-out half of the markets**, still run once. (Until 2026-12-27 discovery was 1970–1989, and the 1990s and 1950–1969 were held apart as replication: three small tests of which none had enough events.)

**d) Combination rules (tier P).** Only fixed forms with no fitted weights: `ratio`, `spread`, `zproduct` (product of expanding-window z-scores), `and_quintile` (both in the risky quintile), `divergence` (13-week changes of opposite sign while one series is at a 52-week extreme), `conditional` (A's percentile counted only while B is in a stated state), `meta`. At most 3 components. Each pair needs a stated reason, or it is logged as tier C. An optional brute-force pair scan (e.g., all pairs among the top 30 training-period indicators, or tree-based interaction ranking) may run **on discovery data only** to generate hypotheses; every scanned pair counts in the trial log, and survivors still need replication and the frozen test.

**e) Short-history data.** Alternative data that starts after ~2004 (search trends, social media, app downloads, prediction markets, crypto) cannot be trained on 1970–1999. It is tested on the events it has (with very wide intervals), is graded U or C until enough live and out-of-sample events accumulate, and gets zero weight until it earns grade B. In `production-v1` it can earn a training grade from cross-validation on its own history (§10 protocol 6).

**f) Publish the graveyard.** The indicators page lists every candidate tested, by tier, with its result, including failures, plus per tier: number tested, number that survived, and the expected number of false discoveries among survivors. This is part of the product's honesty, not a back-office file.

Implementation: `src/second_derivative/indicators/combos.py` (the fixed combination forms), `validation/score.py` and `validation/scorecard.py` (tiered families, hurdles, replication), `backtest/graveyard_report.py` (graveyard report, since 2026-11-26). Candidate list: `research/candidate_indicators.md` (§8.4).

---

## 10c. Testing methodology: how every indicator is tested and scored

**Why this section exists (owner question, 2026-11-08: which methods, backtesting and Monte Carlo, should be used so that every indicator gets an accuracy score).** §10b says *what* must be reported. This section says *exactly how* each indicator is tested, what each Monte Carlo method is for, and how the **Accuracy Score (0–100)** and grade are computed. It applies to every indicator in §8, §9b and §8.4; 10c.8 adapts it to scores, alerts, analogs and Portfolio Risk outputs. Where this section and §10b differ, this section wins.

### 1. Two traps that shape the whole design
1. **"Percent correct" is not accuracy here.** About half of all 12-month windows contain a 10% correction and roughly 1 in 7 contain a bear market, so "never a bear market" is right ~85% of the time and worthless. Every accuracy measure is **skill relative to the base rate** (ranking, Brier skill, hit rate minus false-alarm rate), never raw percent correct.
2. **Few independent events, very persistent data.** CAPE, credit spreads and the yield curve move slowly, and weekly 12-month labels overlap 51 of 52 weeks. Tests that treat each week as independent find "significance" in pure noise (10c.6 measures how often). So **significance always comes from Monte Carlo tests that keep the persistence of both series (10c.5), and confidence intervals come from block, episode or calendar-block bootstraps.**

### 2. Test setup (per indicator × score it feeds)
- **Grid:** weekly as-of dates (Friday close) through `asof()`; monthly and quarterly indicators carry their latest *published* value. Same grid for every indicator so results are comparable.
- **Feature:** the expanding-window percentile x_t (§6), oriented by the YAML sign so higher = more risk. Discrimination tests (AUC, IC) are rank-based and fit nothing.
- **Labels:** §10 (§9b for sectors) at 1, 3, 6, 12 and 24 months. The last h months of a sample have no complete label and are excluded (scored later in the live record).
- **Primary target (pre-registered, new YAML field `primary_target`):** `{score, horizon_months, statistic}`, default the score's 12-month label with AUC. The headline Accuracy Score uses only the primary target, so the best-looking horizon can't be picked afterwards. Other horizons are shown.
- **Timing class (pre-registered, new YAML field `timing: leading | coincident`).** Leading indicators are judged on warning before the event; coincident ones (Sahm rule, state labour breadth, Beige Book tone, CFNAI) are judged on detection speed and labelled "confirms, does not lead" in the UI. Their label (`spec/decisions.md` 2026-12-27) is 1 in the first 26 weeks of a recession, unknown in the rest of it and in the 52 weeks after, 0 otherwise; the significance test, D, K, S, the noise line and leave-one-out all use it, and W is gate 5 (10c.7). A flag that comes on d weeks late, without false alarms, has 2 × AUC − 1 = 1 − d/26. A grade earned this way says "detects a recession under way" and gives no weight in Recession Risk.
- **Two views for warning scores (CRS, BRS, RRS):** *all weeks* (the score's real target) and *early-warning weeks* = weeks where the S&P 500 is within 5% of its 52-week high (CRS, BRS) or no recession is under way (RRS). Early-warning weeks stop an indicator getting credit for "predicting" a decline that has already started. BTS and RBS use their own labels, which already condition on the drawdown state.
- **Probability mapping (so an indicator can be scored as a forecast):** logistic regression of the label on x_t, slope constrained ≥ 0 (fixed sign), with Firth's bias-reduced penalty for rare events (Firth 1993; King & Zeng 2001). Fitted on training data only; walk-forward refits each January on all earlier data. Isotonic regression is the model-free check.
- **Warning flag:** the YAML threshold (default expanding percentile ≥ 80), frozen before testing.

### 3. Samples and validation schemes
| Sample | Data | Use |
|---|---|---|
| Discovery | US 1950–1999; discovery markets, each from its first month to 1999; sector panels 1950–1999 (§9b) | significance test and tier hurdle |
| Frozen holdout | US 2000–2026 **plus held-out markets** | the replication (§10b.10); run once per frozen version; headline out-of-sample score |
| Live | since launch | live score as 12-month windows close |

**Held-out markets (new; changes §10b.2 and §10b.10(c)).** US 2000–2026 holds only ~11 corrections and ~5 bear markets, too few to tell a good indicator from a lucky one (10c.9). Before any testing, list the developed markets with ≥ 40 years of monthly share prices and interest rates (candidate source: OECD Main Economic Indicators on FRED, e.g. `SPASTT01xxM661N` share prices, `IRLTLT01xxM156N` 10-year yields, `IR3TIB01xxM156N` 3-month rates; verify IDs and coverage at build time) and **randomly split them** (seed recorded in `reports/`) into discovery markets and held-out markets. Held-out markets are not opened until the frozen test.
- International label: local index drawdown ≥ T_m within 12 months, T_m = 10% × σ_m/σ_US rounded to the nearest 5%, floor 10% (the §9b rule), frozen before testing. Monthly closes understate drawdowns slightly; documented, not corrected.
- Only indicators that can be built the same way abroad (prices, trend, volatility, yields, curve, inflation, unemployment, credit growth, valuation where data exist) are tested on other markets. The list, the markets and the OECD series are pre-registered in `config/international.yaml` (2026-11-20, before any real indicator was tested): Correction Risk only, from monthly OECD data; daily-price indicators are not rebuilt from monthly averages. US-only indicators are scored on US samples only, so their intervals are wider and their scores lower. That is intended.
- Markets crash together (1987, 2008, 2020), so extra markets add fewer independent events than their raw count. Multi-market intervals use a **calendar-block bootstrap** (the same calendar blocks for every market), and pages report effective events n_eff = n / (1 + (m − 1)ρ̄), ρ̄ = average cross-market correlation of the labels.

**Within-training validation** (training grade and anything fitted):
- **Purged walk-forward:** expanding window, refit each January, predict the next 12 months; drop the last h of training labels (they overlap the test window) plus a 4-week embargo (López de Prado 2018).
- **Combinatorial purged cross-validation (CPCV):** 10 contiguous blocks, test on every pair (45 splits), purge h weeks on both sides of each test block, 4-week embargo. Training BSS, ΔLogLoss and calibration use these out-of-fold predictions, never in-sample fits. Also feeds the probability of backtest overfitting (§10b.4) for anything tuned.
- **Leave-one-episode-out (LOEO):** drop each episode window (104 weeks before the peak to the recovery) in turn and recompute AUC and the Monte Carlo p-value. If dropping any single episode makes p ≥ 0.10, the indicator "rests on one episode" and is capped (10c.7). All windows are read on one set of surrogates, the one that gave the tested p (`spec/decisions.md` 2026-12-25 and 2026-12-27).

### 4. What is measured (adds to §10b.3)
- **Discrimination:** AUC on all weeks and on early-warning weeks; PR-AUC for rare targets (BRS, RRS); **lead-time profile** = AUC for "episode peak within (k, k+13] weeks" for k = 0, 13, 26, 39, which shows whether an indicator leads or only reacts.
- **Warning quality at the frozen threshold (early-warning weeks):** hit rate, false-alarm rate and **J = hit rate − false-alarm rate** (Peirce / Hanssen-Kuipers skill score); time in alarm; episode table (warned = flag on for at least half of the 13 weeks before the peak; lead = start of the last continuous warning spell before the peak).
- **Probability accuracy:** Brier; **BSS against the training-period base rate** (the forecast someone could have made at the time, never the test period's own base rate); log loss; Murphy (1973) decomposition into reliability, resolution and uncertainty; reliability diagram with consistency bars (Bröcker & Smith 2007).
- **Continuous:** Spearman IC vs forward max drawdown; quintile drawdown and return bars.
- **Coincident indicators:** detection delay (weeks from event start to flag; events before the indicator's first reading are left out) and false-detection rate.
- **Hazard check (robustness; avoids overlapping labels entirely):** discrete-time hazard model of "an episode peak occurs next week" on x_t (Shumway 2001); hazard ratio top vs bottom quintile with an episode-clustered interval.

### 5. Monte Carlo and resampling methods: what each one is for
| # | Method | Question it answers | How | Settings |
|---|---|---|---|---|
| M1 | Stationary block bootstrap (Politis & Romano 1994), episode bootstrap, calendar-block bootstrap | How uncertain is each metric? | Resample (x_t, y_t, flag_t, forecast_t) jointly in blocks of random length; mean block length by Politis & White (2004, corrected by Patton, Politis & White 2009), never below the horizon (52 weeks for 12m). Also resample whole episodes and calm spells; report the wider interval. Multi-market: same calendar blocks for all markets. | B = 2,000; percentile intervals; fixed seed |
| M2 | Circular-shift (rotation) test | Is the indicator's timing relative to the events special, or would any alignment do as well? | Shift the indicator against the labels by every offset k with 104 ≤ k ≤ T − 104 weeks, wrapping around; recompute the statistic; p = (1 + #{null ≥ observed}) / (1 + N). Keeps the persistence of both series and destroys only the alignment; all shifts at once with one FFT. **Fast screen only:** with ~10 events it passes too many useless indicators (8% at the 5% level in 10c.6), because 27 years of persistent data hold only a dozen or so effectively different alignments. Never used alone for a hurdle. | every allowed shift (~1,350 for 30 years of weeks) |
| M3 | Surrogate indicators: IAAFT (Schreiber & Schmitz 1996) | Could a meaningless series with the same distribution and persistence pass the whole pipeline? | Generate surrogates with the indicator's exact distribution and power spectrum and run each through the full pipeline (threshold, mapping, Accuracy Score); p = (1 + #{surrogate statistic ≥ observed}) / (1 + B). **Primary significance test:** it held its size in 10c.6 (4.5% at 5%, 1.2% at 1%). Also gives the noise line (null distribution of the Accuracy Score). Several markets: multivariate IAAFT with the same random phases for every market's series, so cross-market correlation is kept (Prichard & Theiler 1994). Trending series: surrogates of the differences, re-integrated. p-values below 1/B from a generalised Pareto tail fit (Knijnenburg et al. 2009). IAAFT assumes a linear process, so M7 must also check its size against regime-switching nulls. | B = 10,000; tier C and P: 50,000 or the tail fit |
| M4 | Matched random alarms | Would random warnings that are on as often and for as long have done as well? | Simulate two-state Markov alarm series with the indicator flag's share of time in alarm and mean spell length; compute hit rate, J and lead times. The real flag must beat the 95th percentile (99th for tier C). Catches indicators that "warn before everything" by being on most of the time. | B = 10,000 |
| M5 | Random event dates | Do readings before real peaks differ from readings before arbitrary dates? | Place the same number of pseudo-peaks on random early-warning weeks (minimum spacing as real peaks); compare the average path before real and pseudo peaks. Backs every event-study and lead-time claim. | B = 10,000 |
| M6 | Placebos and positive controls | Is the pipeline neither too loose nor blind? | Negative: tier N indicators, random walks, indicators lagged 24 months; all must fail. Positive: a noisy copy of the future drawdown and the real indicator moved 12 months forward (it "sees" the future); both must pass. Run on every pipeline release. | every release |
| M7 | Pipeline simulation study | With our real event counts and basket size, how many false winners get through, and how often is a real signal found? | Synthetic market (GARCH, fat tails) with synthetic indicators that have the persistence of the real candidates: nulls, and signals with known true AUC 0.55–0.80. Run the discovery test and the training score of the repaired pipeline (`validation/power_study.py`; design in `spec/decisions.md` 2026-12-28) on a basket of the real size, with its real families. Measure realised false discovery rate among survivors (target ≤ 10%), power by true AUC, bootstrap coverage, and the null distribution of the Accuracy Score. If realised FDR > 10%, tighten the hurdles, then freeze them. **Runs in phase 1 before any real indicator is tested.** First version: 10c.6. | ≥ 1,000 synthetic baskets |
| M8 | Monte Carlo error | Is the p-value itself precise? | Report SE = √(p(1 − p)/B) next to every Monte Carlo p-value; choose B so SE < p/5 at the hurdle. | — |

**What Monte Carlo is not for:** simulating artificial price histories to "test" a real indicator. A simulated market does not contain the economic mechanism the indicator is meant to capture, so passing or failing there says nothing about real predictive power. Synthetic markets test the testing machinery (M7) and, since 2026-12-23, serve as a second null (next paragraph). Portfolio Risk uses Monte Carlo for a different job, scenario simulation (§9c).

**Simulated markets as a second null** (repair 2; design in `spec/decisions.md`, 2026-12-23 and 2026-12-24). An indicator made from the same prices as its label is linked to it even when nothing can be forecast, and surrogates (M3) break that link, so their p is too small. Such an indicator must also beat markets redrawn from 1950 in blocks of whole days (21 on average), on which it and its label are recomputed. Simulated p = (1 + #{path AUC ≥ observed}) / (1 + paths); the larger of the two p-values counts for the hurdle and LOEO, and the noise line comes from the paths. Beating them is necessary, never evidence of skill by itself. A run stops if the simulated p rejects at 5% in fewer than 3% or more than 7% of held-back paths. It covers market cards built from stock prices (not `complexity_timing`, `cay` and the readers of option prices, which keep the surrogate p and stop the run if they pass) (`backtest/simulated.py`) and sector cards built from the industry files (`backtest/simulated_sectors.py`).

**Hurdles in Monte Carlo terms.** The §10b.10(b) hurdles apply to M3 p-values through the one-sided normal equivalent z = Φ⁻¹(1 − p): |t| ≥ 2.5 ↔ p ≤ 0.0062; 3.0 ↔ p ≤ 0.00135; 3.5 ↔ p ≤ 0.00023. One 27-year sample rarely reaches these (10c.6), so the discovery test pools all discovery samples (US 1950–1999, discovery markets, sector panels): pooled statistic = n_eff-weighted average AUC, null from multivariate surrogates of all samples at once. Benjamini-Hochberg (Benjamini-Yekutieli for heavily overlapping variants) runs over all market and sector tests together on these p-values. Newey-West, Hodrick (1992) 1B and IVX (Kostakis, Magdalinos & Stamatogiannis 2015) t-statistics are reported as secondary checks only: Newey-West over-rejects with persistent predictors and long overlapping horizons (Ang & Bekaert 2007; Stambaugh 1999 small-sample bias).

**Comparing many indicators at once.** Claims about the best of a family use White's (2000) Reality Check or Hansen's (2005) SPA test against the best baseline; Romano-Wolf (2005) StepM identifies which indicators beat the base rate with family-wise error control; the Model Confidence Set (Hansen, Lunde & Nason 2011) gives the indicators that cannot be told apart from the best (shown as "top group" on the indicators page). All use the M1 bootstrap.

**Winner's curse.** Indicators that pass a screen look better than they are. Weights use empirical-Bayes shrunk estimates (normal-normal model on logit AUC within each family; Efron 2011). Pages show the raw estimate with its interval.

**Pooling across samples.** Random-effects meta-analysis (REML) of each statistic across independent samples (US eras, markets, sector panels), with heterogeneity I² and a prediction interval. High heterogeneity lowers the stability part of the score.

**Combinations (tier P) and incremental value.** A combination must beat each component on CPCV out-of-fold log loss, with the interval of the difference from a paired M1 bootstrap (DeLong's ΔAUC test assumes independent observations, so it is never used alone). Incremental value for weights: add-one ΔLogLoss against the category without the indicator, same method, training only.

### 6. Calibration simulation (first run, 2026-11-08)
A first version of M7 was run to check the methods above before anything real is tested. Setup: synthetic weekly market (GARCH(1,1), Student-t shocks, ~16% annual volatility); 27-year samples like US 2000–2026 (median 10 corrections of 10%+ per sample); one indicator per run with weekly persistence 0.97 (half-life ~23 weeks, like credit spreads or valuation). Useless indicators are unrelated to the market; useful ones raise future volatility and lower future returns when high, with true AUC 0.63, 0.72 or 0.75. 1,000 runs per level for the score (300 bootstrap resamples each); 400 per level for the surrogate test (300 IAAFT surrogates each). The build session rebuilds this in `validation/simulation_study.py` with the real event counts, each candidate's real persistence and regime-switching nulls, and freezes the hurdles from it. Prototype scripts and raw results: `research/simulations/` (seeded; not production code).

**How often each test passes a useless indicator (should be 5% and 1%), and how often it finds a useful one (at the 5% level):**
| Test | Useless passes at 5% | Useless passes at 1% | Finds true AUC 0.63 | 0.72 | 0.75 |
|---|---|---|---|---|---|
| Naive Mann-Whitney (each week treated as independent) | 38.7% | — | 88.9% | 99.7% | 100% |
| Newey-West t-test, lag 51 | 11.0% | — | 56.3% | 93.0% | 99.5% |
| Circular shift (M2) | 8.3% | 4.0% | 47.9% | 88.0% | 97.4% |
| IAAFT surrogates (M3) | 4.5% | 1.2% | not run | 81.0% (48.5% at 1%) | not run |

Newey-West |t| > 3 passed 1.7% of useless indicators (nominal 0.13%). The circular-shift test's smallest possible p (about 1 in 1,200) was reached by 2–3.5% of useless indicators.

**Accuracy Score on one 27-year sample, before gates:**
| | Useless | True AUC 0.63 | 0.72 | 0.75 |
|---|---|---|---|---|
| Median score | 0 | 22 | 60 | 79 |
| Reaches 25 (C) | 7.4% | 48% | 89% | 98% |
| Reaches 50 (B) | 1.2% | 20% | 65% | 86% |
| Reaches 70 (A) | 0.1% | 7% | 36% | 64% |
| Reaches 50 if the parts used point estimates instead of 10th percentiles | 7.0% | 48% | 90% | 98% |

Noise line (95th percentile of useless indicators): 35. **Bootstrap intervals:** the one-sided 97.5% lower bound for AUC held in 91.6–95.5% of runs, so block-bootstrap intervals are somewhat too narrow with ~10 events; use the wider of the block and episode bootstraps and check coverage in M7.

**Rules that follow (written into 10c.5 and 10c.7):**
1. Naive and Newey-West p-values are never used for decisions.
2. The surrogate test (M3) is the significance test; the circular-shift test (M2) is a screen.
3. One 27-year sample rarely gives strong evidence: a useful indicator (true AUC 0.72) passes at 1% only about half the time. Tier hurdles are tested on the pooled discovery samples; replication stays separate (on the holdout).
4. Skill parts use 10th percentiles; point estimates would let 7% of useless indicators reach 50.
5. Before gates, 7.4% of useless indicators reach 25 on one sample. The training hurdle on separate data and the noise line must bring that below 1%; M7 confirms this before freezing.
6. Power is limited: on one 27-year sample a useful indicator (true AUC 0.72) reaches an A-level score only about a third of the time, and a modest one (0.63) is missed about half the time. More independent events (held-out markets, live time) are the only real fix.

### 7. The Accuracy Score (0–100)
Computed per indicator × score fed, on the primary target, separately for training (out-of-fold), frozen holdout (the headline) and live.

**Accuracy Score = 100 × (0.40·D + 0.20·K + 0.15·W + 0.15·S + 0.10·R)**

| Part | Name | Formula | Plain meaning |
|---|---|---|---|
| D | Discrimination | clip((AUC₁₀ − 0.50) / 0.20, 0, 1) | Ranks risky weeks above calm ones; 0.50 is a coin flip, full marks at 0.70 |
| K | Probability skill | clip(BSS₁₀ / 0.10, 0, 1) | Its probabilities beat the training base rate; full marks at +10% |
| W | Warning quality | clip(J₁₀ / 0.40, 0, 1) on early-warning weeks | Hit rate minus false-alarm rate at the frozen threshold; full marks at 0.40 |
| S | Stability | max(0, 2·share − 1) | share = fraction of decades and markets (each with at least one event) where AUC > 0.5; coin-flip consistency (50%) scores 0 |
| R | Replication | share of independent samples with Monte Carlo p < 0.05, same sign; 0 before the holdout | Works again on data it was not found on |

Subscript ₁₀ = the 10th percentile of the M1 bootstrap distribution. Each skill part is scored at the pessimistic end of its range (the value it beats in 9 of 10 resamples), so a lucky streak in a small sample cannot earn a high score, and the same estimate earns more credit when it rests on more events. clip(v, 0, 1) limits v to 0–1.

**Gates (applied in this order):**
1. Fewer than 3 independent events in the sample → no score ("not enough events").
2. Fails its tier hurdle in training (10c.5) → score capped at 20, label "no evidence of skill", weight 0.
3. Score below its **noise line** (the 95th percentile of its own null distribution: M3 surrogates with the same persistence and the same events, run through the score) → grade U, label "indistinguishable from noise", whatever the number. With few events the noise line can sit well above 25 (about 35 for one 27-year sample in 10c.6).
4. Rests on one episode (LOEO, 10c.3) → capped at 49.
5. Coincident indicators: W is replaced by detection quality = clip(1 − median delay / 26 weeks, 0, 1) × (1 − false-detection rate).

**Grade (replaces the AUC rules in §10b.6; the §10b.6 rules on how grades set weights still apply):**
| Grade | Accuracy Score | Also required |
|---|---|---|
| **A · Proven** | ≥ 70 | ≥ 8 independent events; tier hurdle passed; holdout Monte Carlo p < 0.01; survives LOEO |
| **B · Supported** | ≥ 50 | ≥ 5 events; tier hurdle passed; holdout p < 0.05 |
| **C · Weak** | ≥ 25 | tier hurdle passed in training; the highest grade before the holdout |
| **U · Unproven** | < 25, or any gate failed | — |

The weights, scaling constants and cut-offs are frozen with `frozen-v1` and change only through a new frozen version. They were checked against the calibration simulation (10c.6); rerun M7 with the real event counts and basket size before freezing, and adjust only if a random indicator reaches grade C more than 5% of the time.

**Display:** "Accuracy 74/100 · grade A", the five parts as bars, the noise line (null 95th percentile from M3), and the plain sentence (§10b.7).

### 8. Same machinery for everything else
- **Composite scores** (CRS, BRS, RRS, BTS, RBS, sector scores, category scores): same formula; must also beat the §10 baselines (Diebold-Mariano-HLN, §10b.3).
- **Alert rules:** Accuracy = 100 × (0.50·W + 0.30·S + 0.20·R), significance from M4; lead-time distribution shown.
- **Distribution forecasts** (analog ranges, Portfolio Risk drawdown quantiles): Accuracy = 100 × (0.40·Cv + 0.40·Q + 0.20·S). Cv = clip(1 − mean |actual − nominal coverage| / 0.15, 0, 1) over the 50/80/90% ranges, capped at 0.5 if Kupiec or Christoffersen rejects at 5%. Q = clip(skill₁₀ / 0.10, 0, 1), skill = 1 − pinball loss (CRPS for full distributions) / benchmark loss (base-rate analog forecast; volatility-scaled drawdown for portfolios).
- **Volatility forecasts and level-calculator probabilities:** the distribution-forecast and event-probability formulas above, with the details in §20.5: QLIKE skill against `vol_implied` in place of the pinball skill, coverage of the 80% range, and reliability of the touch chances on a fixed grid.
- **Probabilities of events** (liquidation probability, analog P(further −10%)): the D, K, S, R parts with weights renormalised.
- **Regime states:** concordance between state order and forward drawdown (an AUC-type statistic) plus persistence; D, S and R parts.

### 9. Power: what the event counts can prove
95% intervals for AUC by the Hanley & McNeil (1982) approximation, counting episodes as the unit:

| Sample | Events vs non-events (approx.) | True AUC 0.65 | 0.75 | 0.85 |
|---|---|---|---|---|
| US 2000–2026, corrections | 11 vs 15 | 0.43–0.87 | 0.55–0.95 | 0.69–1.00 |
| US 2000–2026, bear markets | 5 vs 20 | 0.36–0.94 | 0.48–1.00 | 0.63–1.00 |
| US + ~6 held-out markets, if independent | ~40 vs ~60 | 0.54–0.76 | 0.65–0.85 | 0.77–0.93 |

The last row is a best case because markets crash together; use n_eff (10c.3). Conclusion: on the US holdout alone only very strong indicators (true AUC ≳ 0.85) can be told apart from chance, and nothing can be proven for Bear Risk on US data alone. Held-out markets are the main lever for precision; live time is the other. This is why the score uses lower bounds and why grade A needs ≥ 8 events.

### 10. Order of work for each indicator
1. Pre-register the YAML: sign, `primary_target`, `timing`, threshold, tier, family, hypothesis. Commit.
2. Data audit: point-in-time check, revision gap, history ≥ `min_history_months`.
3. Discovery test: M2 as a fast screen, then M3 on the pooled discovery samples, Benjamini-Hochberg over all market and sector tests, tier hurdle.
4. Replication: on the holdout only (step 9), one-sided p < 0.05, same sign.
5. Robustness: LOEO, sensitivity grid on the parameter menu, sub-periods, revision bias, M4 and M5.
6. Incremental value (for weights).
7. Training Accuracy Score and grade → weight (§10b.6).
8. Freeze (`frozen-vN`): record the held-out market list, seeds and B values.
9. Run the holdout once → out-of-sample Accuracy Score and grade (the headline).
10. Live: score updates as live windows close; grades can fall.

### 11. Implementation
- `validation/montecarlo.py` (M2 rotation via FFT, M4 matched alarms, M5 random dates), `validation/surrogates.py` (IAAFT, generalised Pareto tail p-values), `validation/bootstrap.py` (stationary, episode and calendar-block bootstraps; automatic block length), `validation/cv.py` (purged walk-forward, CPCV, LOEO), `validation/score.py` (Accuracy Score, gates, grade), `validation/power_study.py` (M7; its made-up markets are in `simulation_study.py` and `pooled_study.py`), `validation/compare.py` (Reality Check/SPA, StepM, Model Confidence Set, meta-analysis, empirical-Bayes shrinkage).
- Libraries: `arch` (`arch.bootstrap`: StationaryBootstrap, optimal_block_length, SPA, StepM, MCS), SciPy (`genpareto`), statsmodels. Verify versions at build time.
- Compute: rotation tests are cheap (all shifts in one FFT); IAAFT surrogates dominate. Roughly 470 candidates × ~2 scores × 4 samples × 10,000 surrogates is hours, not days, on a multi-core machine or GitHub Actions; cache surrogates per indicator and parallelise by indicator.
- Tables: add `accuracy_scores(object_id, score_fed, version, sample, accuracy, d, k, w, s, r, null_p95, gates, grade, n_events, n_eff, computed_at)`; `trial_log` also records every Monte Carlo seed and B.
- Tests: metric functions against fixtures with known answers; a small M7 run in CI checks realised FDR, test size and bootstrap coverage stay within tolerance.
