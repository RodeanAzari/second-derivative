# Second Derivative spec: Volatility outlook

Part of the master plan in `CLAUDE.md`. Section numbers are global: "§9c" means section 9c wherever it lives (map in `docs/buildplan.md` §0).

## 20. Volatility outlook (owner decision 2026-11-11)

**Why this section exists.** The owner asked whether the product can forecast volatility, compare the forecast with option-implied volatility, and say when to sell puts, calls or condors and when to close them. The answer recorded here: **build the forecast, the comparison and a level calculator; do not build trade instructions.** The owner agreed (2026-11-11).

### 20.1 What it is, and what it is not
| Output | Question | What it estimates |
|---|---|---|
| **Volatility forecast** | How rough will the next weeks be? | Realised volatility of the S&P 500 over the next 9, 30 and 93 calendar days ("about 1 week", "1 month", "3 months"), annualised, with an 80% likely range |
| **Gap to implied** | Is that already in option prices? | Implied volatility for the same window minus the forecast, in volatility points, and where that gap sits in its own history |
| **Level calculator** | How likely is the index to reach a level by a date? | Chance of closing at or beyond a chosen level on any day up to a chosen date, and of finishing beyond it on that date: once from the model, once as priced by options |

**It is not a trade signal.** The site never names a strategy, a strike, an expiry or an entry or exit. The words "sell", "buy", "write", "collect", "premium to harvest", "rich", "cheap", "overpriced", "underpriced", "edge" and "opportunity" never appear in any volatility output, page, email or alert. The gap is described only as "narrower than usual", "usual" or "wider than usual". CLAUDE.md §1 ("not a buy/sell signal service") applies in full. Reasons, so nobody reopens this by accident:
1. **Risk and price move together.** When risk rises, implied volatility rises too. A higher score says nothing about whether an option is worth selling: that depends on risk against price, and price history for options is paid data (§0 decision 13).
2. **The premium is pay for crash risk.** Implied volatility has averaged about 4 points above realised (VIX 19.3 against 15.1 realised, 1990–2018; Bondarenko 2019 for Cboe). The losses of option sellers arrive together and rarely, so a timing rule would be judged on a handful of months. That is the low-power problem of §10c.9 again.
3. **A strike, a date and a close instruction is a recommendation,** and tied to one member's contract it is tailored advice (§14).

### 20.2 Target
- Daily log return of the S&P 500 price index, close to close: `r_t`.
- Realised variance over a window of `n` trading days starting the day after the as-of date: `RV = (252 / n) × Σ r²`. Volatility is its square root, shown as a percentage. The window is defined in calendar days (9, 30, 93) so that it lines up with the Cboe indices; `n` is the number of NYSE trading days inside it.
- Close-to-close is the target because it exists from 1928, matches the product's closing-price convention (§5) and is what a level touched "on a closing basis" depends on. Range-based daily variance (Parkinson 1980; Garman-Klass 1980) from daily open, high, low and close is used as an **input** where it exists, never as the target.
- High-frequency realised measures are not used: the Oxford-Man Realized Library stopped in mid-2022 and the open replacement (VOLARE, 2026) starts in 2009–2015. Intraday index data is paid (§0 decision 5).
- All models are fitted to **log variance**, so forecasts are always positive and errors are close to symmetric. The published point forecast is the median (`exp` of the log forecast); the mean, where needed for the variance comparison, adds the usual half-variance correction.

### 20.3 The model ladder (fixed forms, written before any fitting)
| Id | Model | Notes |
|---|---|---|
| `vol_rw` | Last window's realised volatility | floor |
| `vol_ewma` | EWMA of squared returns, λ = 0.94 fixed | the RiskMetrics rule; no fitting |
| `vol_garch` | GJR-GARCH(1,1), Student-t errors (`arch`) | standard benchmark |
| `vol_implied` | `log RV = a + b × log(implied²)` | implied volatility with its average premium removed. **The benchmark to beat.** |
| `vol_har` | HAR: log variance on its 1-, 5- and 22-day averages, plus a leverage term (the past 5- and 22-day return when negative) | Corsi 2009; Corsi and Renò 2012 |
| `vol_har_iv` | `vol_har` plus log implied variance | the candidate for publication |
| `vol_har_iv_mood` | `vol_har_iv` plus fear, `(50 − market_mood) / 50` (spec/08 §8.4) | sign fixed at ≥ 0 before fitting (fear = more volatility ahead); compared with `vol_har_iv`, not with the rung below it in this table; 8 parameters. Added 2026-11-21 (owner), before any fitting |
| `vol_har_iv_x` | `vol_har_iv` plus: Correction Risk level above normal, its 13-week slope, the regime state, and the count of scheduled events (FOMC, CPI, payrolls) inside the window | every added sign fixed at ≥ 0 before fitting (§2 rule 4); published only if it beats `vol_har_iv` |

Rules:
1. At most 8 fitted parameters per horizon, except `vol_har_iv_x`, which has 11 (HAR 3, leverage 2, intercept, implied, plus its 4 added terms; owner accepted 2026-11-21). No machine-learning model, no search over forms: the ladder above is the pre-registration.
2. One model per horizon (9, 30, 93 days), each fitted directly to its own window. No scaling a 30-day forecast by the square root of time.
3. **Which one is published** is decided on training data only (§20.5): the highest rung that beats the rung below it (`vol_har_iv_mood` and `vol_har_iv_x` are two separate branches above `vol_har_iv`, each compared with it; if both beat it, the one with the lower QLIKE is published). If nothing beats `vol_implied` at a horizon, the page shows `vol_implied` for that horizon and says "our forecast adds nothing to option prices at this horizon". That is an acceptable result, not a failure to hide.
4. **Likely range.** The 80% range comes from the model's own out-of-sample log errors on the training walk-forward, taken separately for calm, middle and stressed starting conditions (terciles of the forecast). Its coverage is tested (§20.5).
5. The forecast does **not** feed Correction Risk, Bear Risk or any other score in v1, and the frozen `vol_touch_prob` baseline of §10 is not replaced by it. A forecast-based premium (`implied² − forecast²`) may be pre-registered as a candidate indicator at a later January refit (§10 protocol 7), with its own scorecard.

### 20.4 Samples under the frozen-test rule (§2 rule 3)
| Model family | Training era | Why |
|---|---|---|
| Realised only (`vol_rw`, `vol_ewma`, `vol_garch`, `vol_har`) | 1928–1999 | daily closes from 1928; range-based inputs from 1982-04-21 (§20.9) |
| With implied (`vol_implied`, `vol_har_iv`, `vol_har_iv_x`) | 1990–1999, with VXO for 1986–1989 as a flagged proxy | the VIX begins in 1990 |

- Ten years of implied history is a small training sample: about 120 non-overlapping months. The parameter limit above is there for that reason, and every scorecard states the sample.
- The 9-day and 3-month implied indices (VIX9D, VIX3M) begin after 2000 (confirm the dates from the downloads). So in training, and in the frozen model, the implied input at every horizon is the 30-day VIX. On the page the comparison uses the matching index (VIX9D, VIX, VIX3M). Adding the matching indices as model inputs is a change for a January refit, never a quiet edit.
- **Holdout:** US 2000–2026, opened once with everything else in phase 4. With more than 300 non-overlapping months and about 6,700 daily forecasts, this is the best-powered test in the whole product. Say so on the record page, and say equally plainly what it finds.
- Daily forecasts of a 30-day window overlap. Headline statistics use non-overlapping windows; daily statistics use the block bootstrap and HAC errors of §10c.5 (M1).

### 20.5 How it is tested (adds to §10b and §10c)
- **Loss functions:** QLIKE (primary) and squared error on variance. Both rank forecasts correctly when the target is a noisy proxy (Patton 2011). Mean absolute error in volatility points is shown for readers and never used for ranking.
- **Against the ladder:** Diebold-Mariano (HAC) for each pair of neighbours; the Model Confidence Set (`arch`) across the whole ladder.
- **Does it add to option prices?** Encompassing regression of realised log variance on `vol_implied` and the candidate together: the candidate must carry a positive, significant coefficient. Mincer-Zarnowitz regression for bias (intercept 0, slope 1).
- **Skill:** `1 − QLIKE(model) / QLIKE(vol_implied)`, in percent, by horizon. Expect single digits. Liang, Wei and Zhang (2020) find implied volatility improves realised-volatility forecasts at every horizon from 1 to 22 days in eight markets: the options market already holds most of the information.
- **Likely range:** the 80% range must cover about 80% (Kupiec and Christoffersen tests, as in the phase 3c gate).
- **By condition:** calm, middle and stressed starts; windows with and without scheduled events; the 20 largest misses listed by date with forecast, implied and realised.
- **Grade.** Volatility forecasts are graded as distribution forecasts under §10c.8: `Accuracy = 100 × (0.40·Cv + 0.40·Q + 0.20·S)`, with Q built from the QLIKE skill against `vol_implied` (`Q = clip(skill / 0.10, 0, 1)`) and S the stability of that skill across decades. Level-calculator probabilities are graded as probabilities of events (reliability, Brier, log loss) on a fixed grid: ±3%, ±5%, ±7%, −10% by 9, 30 and 93 days, against two baselines: the lognormal probability from implied volatility and the same from `vol_ewma`.
- **Gate (phase 3d), on pre-2000 walk-forward:** the published model beats `vol_ewma` and `vol_garch` at every horizon (QLIKE, Diebold-Mariano p < 0.10); the range passes its coverage tests; the comparison with `vol_implied` is reported whatever it shows. Report: `reports/volatility_gate.md`.

**Phase-3d gate not met (2026-12-18; owner's choice in `spec/decisions.md`):** the outlook is kept private and labelled as option prices with their average premium removed, with no tested skill beyond them; the 93-day 80% range is not shown.

### 20.6 The implied side and the gap
**Reduced (owner, 2026-12-18; `spec/decisions.md`):** while `vol_implied` is the published rung at every window, only the matching index, the forecast with its range, the difference in points and the price sentence below are built; the percentile, the words and "when the gap was here before" wait until a rung other than `vol_implied` is published.
- Implied volatility by window: VIX9D (9 days), VIX (30 days), VIX3M (93 days). VIX6M and VIX1Y appear on the term-structure chart only; there is no forecast beyond 93 days (the 12-month view is the drawdown outlook, §7).
- **Gap** = implied − forecast, in volatility points. Beside it: its usual size (expanding median, as of the date) and its percentile. Words: below the 25th percentile "narrower than usual", 25th to 75th "usual", above the 75th "wider than usual".
- The page must say, next to the gap: implied volatility is a price, it includes pay for carrying crash risk, and it sits above the forecast most of the time. A wide gap has sometimes meant the market knew something the model did not.
- **"When the gap was here before"**: an outcome table in the style of §19.2 for the gap's current band: how many past windows, how often realised volatility ended above implied, the median and the worst shortfall. Past tense, both sides shown, no "expected" anything.
- The existing `vrp` indicator (§8.1: VIX²/12 minus last month's realised variance) is unchanged. It looks backwards; the gap looks forwards. The page explains the difference in one sentence.

### 20.7 Level calculator
**Inputs.** Index (S&P 500 in v1), a level (percent from the last close, or index points), a date up to 93 days ahead. Above or below the last close are both allowed.

**Outputs.** For the model and for option prices: (1) chance the index **closes at or beyond the level on any day up to the date** ("touches", closing basis; intraday touches are not counted and the page says so); (2) chance it **finishes beyond the level on the date**. Plus a fan chart (50% and 80% ranges of the model's paths, the implied 80% range as an outline, the level, the date) and a grid of standard levels by standard dates.

**Model method.** Filtered historical simulation (Barone-Adesi, Giannopoulos and Vosper 1999): standardised daily residuals from `vol_garch`, block-resampled from the history available as of the date, rescaled so that each path's variance over 9, 30 and 93 days matches the published forecasts; zero drift; 20,000 seeded paths. It reuses the block bootstrap of the §9c path engine (`portfolio/engine.py`) and adds no new model; the variance matches the forecasts in expectation, not path by path (`spec/decisions.md` 2026-12-18, step 6a).

**Option-priced method.** v1 (free data): lognormal with the implied index for the matching window, zero drift, no skew. Label it on the page: "approximate: ignores skew, so it understates how options price large falls". v2 (needs option chains, §0 decision 13): the risk-neutral distribution from listed option prices (Breeden and Litzenberger 1978).

**What the page must explain.** The option-priced chance is not a second opinion about the future. It is a price, and prices for falls include a premium, so it usually sits above the model's chance for levels below the market. The calculator shows "model against price", never "right against wrong".

**Serving.** The surface (levels from −25% to +25% in half-percent steps, every trading day to 93 days) is computed once a day after the close and cached; the calculator interpolates. Every reader gets the same number for the same inputs, which keeps it general information and inside the 300 ms rule (§15.7).

**Tests.** Property tests: touch chance ≥ finish chance; touch chance falls as the level moves away and rises with the date; chance at the last close is 1; no look-ahead; the time machine returns the cached surface (§19.1). Sanity check in the fixtures: for a driftless path the touch chance is close to twice the finish chance.

### 20.8 Where it appears
| Place | What |
|---|---|
| **Volatility › Outlook** (signed in) | the three forecasts with ranges, implied and gap; history chart (realised, forecast, implied); term structure; "when the gap was here before"; what moved the forecast; how the forecast has done, with a link to the record |
| **Volatility › Level calculator** (signed in) | §20.7 |
| **Evidence › Volatility record** (public) | §20.5 in full: loss by model and horizon, skill against implied, range coverage, forecast against realised, largest misses, the sample and its limits |
| Dashboard | one line under the all-scores table: forecast and implied for 30 days, linking to Outlook. Not a score: no state colour, no normal level |
| Time machine (§19.1) | the outlook and the calculator as of any past date, same as-of rule, same badges |
| My rules (§19.4) | new conditions: the 30-day forecast above a number; the gap narrower or wider than usual; the chance of touching a level by a date above a number. The reminder stays the member's own words |
| Alerts (§12) | "Volatility jump": the 30-day forecast rises by a quarter or more in a week |
| Weekly brief | one sentence: forecast, implied, gap in words |
| Data calendar (§19.6) | scheduled events inside each window are the ones the forecast counts |
| Portfolio Risk (§9c), **phase 3c-ii only, after the legal opinion** | for each option position the member already holds on the S&P 500 (SPX, XSP, SPY, ES options): chance the strike is touched before expiry, from the model and as priced, and the change this week. Other underlyings show "not covered". No suggestion of any kind |

Navigation and page layouts: §12 (screens 33–35).

### 20.9 Data
| Series | Source | History | Note |
|---|---|---|---|
| S&P 500 daily closes; open, high, low | prices job (§11) | closes 1928; high and low usable for range-based inputs from 1982-04-21 (`config/volatility.yaml`, `spec/decisions.md` 2026-12-18) | production vendor is §0 decision 3 |
| VIX | Cboe CSV; FRED `VIXCLS` | 1990 | |
| VXO | Cboe archive | 1986–2021 | proxy for 1986–1989 only, flagged |
| VIX9D, VIX3M, VIX6M, VIX1Y, VVIX, SKEW | Cboe CSVs | start dates not stated on Cboe's page: record them from the downloads | all after 2000 except SKEW |
| FOMC, CPI and payroll dates | Federal Reserve and BLS release calendars | scheduled dates only | `available_at` = the date the schedule was published; unscheduled meetings are never back-filled |
| Option chains | OptionMetrics or Cboe DataShop | paid | §0 decision 13; not bought |

Cboe index names and values are Cboe's: showing raw values on a public page needs the display licence of §0 decision 3. Until then public pages show the forecast, the error statistics and the gap as a percentile, not raw index values.

### 20.10 Legal
Not legal advice; these go to the lawyer with the §14 list. (1) Is a volatility forecast, the same for every reader, general information in Ontario? (2) Does a calculator that answers a level and date typed by the reader stay general, given that every reader gets the same answer for the same inputs? (3) Showing the touch chance on a member's own option positions: tailored? (4) Does anything about options specifically (as against shares) change the answers? Until the opinion arrives: the forecast and the calculator are built and kept private with everything else; the positions tie-in is not built.

### 20.11 Implementation
```
src/second_derivative/volatility/
  realised.py      # close-to-close and range-based variance; window arithmetic on the NYSE calendar
  models.py        # the ladder of §20.3: features, fits and forecasts (forms in decisions.md 2026-12-18)
  forecast.py      # fit, select, likely range; reads only through asof()
  implied.py       # index-to-window mapping, gap, percentile, "when the gap was here before"
  touch.py         # filtered historical simulation, lognormal option-priced version, daily surface
  evaluate.py      # QLIKE, Mincer-Zarnowitz, encompassing; wraps validation/ for the rest
  report.py
config/volatility.yaml   # windows, model forms, λ, parameter limits, grid for the calculator
```
- CLI: `uv run sd vol --as-of DATE`. API: `/api/v1/volatility` and `/api/v1/volatility/touch?level=&date=` (§15c).
- Same code path for backtest and live (§2 rule 6); every published forecast is appended to the live log (§2 rule 7).
- Coverage floor: `volatility` joins the 90% list of §15.3.
- Monitoring (§15d): live QLIKE against `vol_implied`, monthly; range coverage over the last 52 weeks.

### 20.12 Honest limits (state on the record page)
1. Expect a small improvement over option prices at best, and none at some horizons.
2. No model sees a shock coming: October 1987, February 2018 and March 2020 are in the list of largest misses and will stay there.
3. Closing prices only: a level touched and recovered within one day is not counted.
4. The option-priced chance in v1 ignores skew.
5. Ten years of implied history before 2000 is thin. The training grade is provisional until the holdout is opened.

### Sources
Bondarenko, "Historical Performance of Put-Writing Strategies", Cboe white paper, 2019. Corsi, "A Simple Approximate Long-Memory Model of Realized Volatility", J. Financial Econometrics 2009. Corsi and Renò, "Discrete-Time Volatility Forecasting with Persistent Leverage Effect", JBES 2012. Patton, "Volatility forecast comparison using imperfect volatility proxies", J. Econometrics 2011. Liang, Wei and Zhang, "Is implied volatility more informative for forecasting realized volatility", J. Forecasting 2020. Barone-Adesi, Giannopoulos and Vosper, "VaR without correlations for portfolios of derivative securities", J. Futures Markets 1999. Breeden and Litzenberger, "Prices of State-Contingent Claims Implicit in Option Prices", J. Business 1978. Hansen, Lunde and Nason, "The Model Confidence Set", Econometrica 2011.
