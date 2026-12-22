# Build plan — Second Derivative

The detailed build specification, moved out of CLAUDE.md on 2026-12-08 so it is not loaded on
every turn. **Not imported**: read the section you need before the work it covers. Section
numbers are unchanged and global, so a reference to "CLAUDE.md §13" (in code, reports or
`spec/decisions.md`) means §13 here. CLAUDE.md keeps the rules every session needs (§2, §18,
condensed §0, §1, §4, §5, §15); where the two differ, this file has the full text and CLAUDE.md
the binding summary. Sections 7–12, 14, 16, 17, 19, 20 live in `spec/` (map in §0).

## 0. Status and open decisions (read first)

**Status (2026-11-15):** phase 1 steps 1 (scaffold) and 2 (store, `asof`, conventions) done. Step 4 (labels, event library v0, `reports/events_v0.md`) done and reviewed by the owner (2026-11-18). Step 5 done (2026-11-19): transforms, normalisation, loader, and 41 pre-registered indicator YAMLs in `config/indicators/`, including the research-paper custom transforms `vol_paradox`, `vrp`, `absorption`, `industry_runup` (with its acceleration variant `industry_runup_accel`) and `vol_touch_prob`. Step 6 (validation core) done (2026-11-19): metrics, M1 bootstraps (stationary, episode, calendar-block), purged walk-forward, CPCV and leave-one-episode-out in `src/second_derivative/validation/`. Step 7 (Monte Carlo) done (2026-11-19): M2 circular shift, M3 IAAFT surrogates (multivariate, tail p-values), M4 matched alarms, M5 random event dates, M6 controls in `validation/montecarlo.py` and `surrogates.py`. Step 8 done (2026-11-20): held-out markets assigned by seed (`config/markets.yaml`), Accuracy Score and gates (`validation/score.py`), M7 simulation study run (`reports/m7_v1.md`): size, FDR and grade-C targets met, hurdles frozen unchanged (`config/hurdles.yaml`); power on US discovery data alone is near zero, so M7 was extended to the seven discovery markets pooled with the US (`reports/m7_pooled_v1.md`, 2026-11-20): pooled size and FDR met, single-test power about double the US alone; international thresholds T_m frozen (`config/market_labels.yaml`); open item: basket power after BH within tiers stays low (owner to weigh). Step 9 (baselines) done (2026-11-20, `reports/baselines_v1.md`, awaiting owner review): for Correction and Bear Risk no baseline beats the base rate before 2000 and volatility only falls back to it; the yield curve is the Recession Risk bar. Step 10 (training scorecards) done (2026-11-21, `reports/scorecards_v1.md`): **no MVP indicator passes its tier hurdle** (all grade U); per the kill criteria the owner chose **percentile display for Correction and Bear Risk** and to keep Recession Risk US-only (`spec/decisions.md` 2026-11-21). Step 11 done (2026-11-21, `reports/composite_v1.md`): the Correction Risk composite (22 tested indicators, §7 prior weights, grade ignored, nothing fitted) shown as its expanding percentile from 1963; coverage tops out at 72% because liquidity, earnings and leverage have no tested indicator (FINRA margin debt, free, would add leverage's 15 points). Step 12 done (2026-11-22, `reports/phase1_gate.md`): **the phase-1 gate is not met** for Correction or Bear Risk, with or without the look-ahead-risk inputs; before 2000 the composite ranked slightly the wrong way (Correction AUC 0.47, log loss 0.751 against the base rate's 0.652). Step 13 done (2026-11-22): owner kept the percentile display and approved phase 2. Margin debt is ingested (2026-11-22: NYSE 1959–2017 from an archived copy, then FINRA); the AAII survey is not (aaii.com blocks automated downloads). Step 3 (ingestion) done: every configured source (FRED/ALFRED, Yahoo, Cboe, Shiller, EBP, Ken French) ingested from real downloads (2026-11-18) and `reports/data_readiness.md` regenerated; open item: the health check flags several publication lags as shorter than first-release delays seen in ALFRED (owner to review). The NYSE calendar now has its pre-1970 holidays (matches Yahoo's S&P 500 dates 1928–1974 exactly). Phase 2 (2026-11-25): wave 1 of the candidate basket and Market mood pre-registered, the negative and positive controls built into every scorecard run, and the **training scorecards v2** run over all of them (`reports/scorecards_v2.md`): controls behave (0 of 84 negatives pass, all 5 positives pass); only `mood_safe_haven` (Bottoming) and `coppock_curve` (Rebound) reach grade A; every Correction, Bear and Recession Risk test is grade U. Step 2 done (2026-11-25, `reports/scores_v1.md`): Recession Risk, Bottoming and Rebound built as percentile composites; none qualifies for probability display. Step 3 done (2026-11-26, `reports/readouts_v1.md`): trend metrics and the read-outs that percentile display allows (normal level, coverage, why it moved, fragile or triggered, volatility only), recomputed from the cached weekly outputs; uncertainty band, risk by horizon and model minus volatility not built (they need a calibrated probability). Step 4 done (2026-11-26, `reports/regime_v1.md`): regime thresholds frozen as written relative to a normal level of 50 (owner; `config/regime.yaml`), states listed for all 12 pre-2000 declines of 10%+; concordance of the states with the forward 12-month drawdown 0.53 (95% interval 0.47 to 0.59), and Decline, Capitulation and Recovery flip every 4 to 8 weeks because Bottoming and Rebound are noisy; owner chose to **hide the regime** (computed and logged, not shown) until a score earns a grade. Step 5 built (2026-11-26, `docs/operations.md`): daily and weekly ingestion jobs on the owner's machine (Windows Task Scheduler into WSL), a run record per run, failure email over SMTP, `releases` per dataset (ended series no longer scheduled or checked), and `sd jobs status` for the two-weeks-green gate; first real runs green apart from NOAA, whose lag was too short (fixed for new rows, history open). The gate itself needs 14 days of runs. Step 6 built (2026-11-26): `uv run sd phase2-gate` writes `reports/graveyard_v1.md` (113 pre-registered: 2 kept, 86 rejected, 25 not tested; every control behaved) and `reports/phase2_gate.md`, **not met yet**: the score and graveyard parts are met, but data health needs two green weeks (since 2026-11-27 a day the PC was off is neutral, `spec/decisions.md`; earliest window ends 2026-12-10). Rerun then and show the owner. Phase 3 step 1 built (2026-11-27, `reports/events_v1.md`): event library v1 (S&P 500 from 1928 and Nasdaq from 1971: 5%+ episodes, 10% zigzag legs, NBER flag, weekly score histories from the pre-2000 cache, near misses); trigger tags for the 67 S&P declines of 10%+ in scope drafted from web research (`config/episode_tags.yaml`), **awaiting owner review**; of the 15 Correction Risk runs of 13+ weeks at or above 70, 13 were followed by a 10% decline and 2 were near misses, but most runs began after the decline had started. Phase 3 step 2 built (2026-11-30, `analog/snapshot.py`): snapshot match on the 16 distinct category scores, ranked among the weeks known at the match date, Ledoit-Wolf Mahalanobis distance, similarity 0-100 from chi-square; candidates are episodes whose trough is final and whose window ended a year before the match date (`spec/decisions.md` 2026-11-30). Overlapping windows make one calendar week the best match for several episodes; step 4 must count it once. Phase 3 step 3 built (2026-11-30, `analog/trendline.py`): banded DTW of the last 26 and 52 weeks of the four score paths against stretches of 0.75 to 1.25 times that length ending in each episode's window, giving the aligned week, the speed ratio and a cost in score points (`spec/decisions.md` 2026-11-30); on real pre-2000 dates its clock positions rarely agree with the snapshot match's. Phase 3 step 4 built (2026-12-01, `analog/forecast.py`, `uv run sd analog --as-of`): combined similarity (snapshot blended with the trendline cost ranked among all past stretches), up to 10 matches with one per calendar week, outcomes read at the snapshot clock and converted by the trendline speed ratio, never past an episode's window; weighted median, 50% and 80% ranges, chances of a further 10%/20% fall, near-miss share, quality and agreement gauges, decline type and difference report; blend and minimum-similarity grid fixed in code for step 5 (`spec/decisions.md` 2026-12-01). On real dates 30-70% of matches have their 12-month horizon cut by the episode window's end. Phase 3 step 5 done (2026-12-01, `reports/phase3_gate.md`, `uv run sd phase3-gate`): **the phase-3 gate is not met**. Coverage is met (80% ranges hold the outcome in 78.9% of 1,666 left-out weeks, 1967-1998; interval 73.5% to 87.0%), but skill is not: the analog forecast's pinball loss (2.07 points) is worse than the base-rate analog forecast's (1.91; clustered t +3.90), and the training folds always chose the strictest minimum similarity, i.e. the most fallback to the base rate. Owner chose (2026-12-01) to **show the analogs as history, not as a forecast**: matches and what followed, labelled "no forecast skill", beside the equal-weight benchmark (`spec/decisions.md`, spec/09). Phase 3b plan approved (2026-12-01): French data for research only, T_s from 1950-1999 volatility, percentile display by default, sector analogs added as history (step 7). Phase 3b step 1 built (2026-12-01, `reports/sectors_v1.md`, `uv run sd sectors`): 15 sector histories from the French industries (value-weighted, from 1926 where the industries exist), thresholds, labels, declines, base rates and recession sensitivity before 2000; T_s frozen with the S&P 500 reference (owner, `config/sector_labels.yaml`). Upcoming catalysts per sector specified (§19.14, phase 5). Phase 3b step 2 built (2026-12-01): the generic sector layer pre-registered (11 `sg__*` YAMLs read through a `sector` provider: the sector's and the French market's total-return indexes with the 1-day proxy lag; new transforms `leadership_break`, `sector_runup`, `sector_runup_accel`, `bsadf`); the explosive-price test runs on the sector's price relative to the market (`spec/decisions.md` 2026-12-01); market scores unchanged (`load_indicators()` returns market indicators unless asked for sector scopes). Phase 3b step 3 built (2026-12-01): 27 sector-specific indicators pre-registered (free data from by 1990: 14 new FRED series, World Bank copper, EIA weekly crude stocks); every sector row's source and first date recorded in the registry; owner approved the pre-registration and a second batch (2026-12-01): 12 more indicators from new sources (WSTS chip billings, NAHB, EIA spot products and rig counts, French industry BE/ME) and two splices (broad dollar, CRE lending standards), 39 sector-specific in all. ALFRED's partial early vintages dated some FRED history late (old dollar index, CPI before 1971, GDP before 1960, mortgage rate before 1980); owner chose to stamp periods before a series' first listed vintage as history, except model indices (`model_history`), and FRED was re-ingested (`spec/decisions.md` 2026-12-01). Phase 3b step 4 built (2026-12-01, `validation/panel.py`, `uv run sd sector-scorecards`): one test per sector indicator x sector score, discovery pooled across the 13 tested sectors (test design in `spec/decisions.md` before any run); the first full run crashed on 2026-12-03 (a cross-validation fold with no training rows; fixed, PR #69, with spliced indicators now read before their main series starts); restarted 2026-12-03, both batches stopping the leave-one-episode-out check at the first breaking window (owner). Batch 1 done (2026-12-04, `reports/sector_scorecards_v1.md`): controls behave (0 of 46 negatives pass, all 3 positives pass); of 44 tests only `sector_drawdown_52_week_high` for Sector Bottoming earns a grade (C), and every Sector Correction Risk and Relative Risk test is grade U. Batch 2 done (2026-12-07, `reports/sector_scorecards_v2.md`; step 4b: crowding and valuation, Relative Opportunity): controls behave (0 of 56 negatives, both positives); all 26 tests grade U (dividend yield against the market passes the hurdle on three scores but does not replicate). Its implausible pre-1970 replication p for the relative valuation indicator was a multivariate-surrogate bug, fixed 2026-12-07 (no grade changes, `spec/decisions.md`). Phase 3b step 5 built (2026-12-08, `reports/sector_scores_v1.md`, `uv run sd sector-scores`): market-layer exposure signs pre-registered (owner, `config/sectors/*.yaml`); the six sector scores for the 13 tested sectors as percentile composites (market 40, generic 30, sector-specific 30, nothing fitted), cached weekly to 1999; value-weighted sector Correction Risk tracks market Correction Risk (correlation 0.90). Phase 3b step 6 done (2026-12-08, `reports/phase3b_gate.md`, `uv run sd phase3b-gate`): **the phase-3b gate is not met**: sector Correction Risk beats its base rate, its 200-day rule and market Correction Risk x sector beta (log loss, one-sided DM p < 0.10, test design pre-registered in `spec/decisions.md` 2026-12-08) in 0 of 13 sectors, 0 of 13 against the base rate and 200-day rule alone, and none in either sub-sample; its AUC is below 0.5 in 6 sectors and 0.6 or more only for banks (0.60) and software (0.75, on 835 weeks). Owner chose (2026-12-08, kill criteria): **hide the sector scores and Theme Stress** (computed and logged, not shown); sectors are shown as history (base rates, past declines, sector analogs); step 7 goes ahead (`spec/decisions.md`). Phase 3b step 7 built (2026-12-08, `analog/sector.py`, `uv run sd analog --sector <id> --as-of`): sector analogs as history for the 13 tested sectors, the market's snapshot and trendline matching on each sector's six score paths and its distinct category scores (21-25 per sector), against the sector's own declines of T_s/2+; labelled "no forecast skill claimed" (not tested) beside the equal-weight benchmark (`spec/decisions.md`). Phase 3b is closed. Owner approved phase 3c-i (2026-12-08): plan in §13 "Phase 3c-i work breakdown" (`spec/decisions.md`). Phase 3c-i steps 1-4 built (2026-12-08, `portfolio/`, `uv run sd portfolio history|outlook|replay`): the four shown model portfolios from free proxies (S&P 500 total return, Nasdaq price, a 10-year par bond on the Fed curve, the bill for the loan); the unconditioned engine (EWMA-filtered historical simulation, 10,000 paths) giving worst-drawdown distributions at 1, 3, 6 and 12 months and the market drawdown outlook; margin and liquidation for `us_equity_150` (never liquidated in its 16 pre-2000 declines: the monthly reset to 1.5x sells stock after each down month); the stress replay. Next: step 5, the gate (test design to be written in `spec/decisions.md` before the run).

**In this folder**
| Path | What |
|---|---|
| `CLAUDE.md` | the rules every session needs (always loaded); `docs/buildplan.md` (this file) holds the full spec |
| `docs/PROGRESS.md` | handoff between sessions: where the build is, next steps, items waiting on the owner (traps are in CLAUDE.md "Known failure modes"). **Read it after CLAUDE.md; update it at the end of every session** |
| `spec/` | the detailed specification, one file per section (map below) |
| `design/` | 42 page designs (35 pages, plus seven `*Public` files showing the free-to-read pages signed out) in the "Night chart A" style, professional edition of 2026-11-18 (visual spec only, §12; file names in its table): public pages (home, how it works, pricing, sign-up, onboarding, waitlist), dashboard (full and plain view, score detail, outcome tables, time machine, data calendar), sectors, volatility (outlook, level calculator), portfolio (model portfolios, my portfolio, before holdings), analogs (closest matches, past declines index and one page), weekly brief (web, email, post-decline review), evidence (6), account (plan and billing, alerts, my rules), and two build-reference sheets (`States.dc.html`, `Locked.dc.html`) |
| `research/indicator_registry.csv` | every indicator in one table with a stable id: 674 rows = 143 core market indicators (§8.1–8.3, including 10 variants split out on 2026-11-18 and 2026-11-19) + 171 sector indicators (§9b, including 6 variants split out on 2026-12-01 and the 5 crowding and valuation rows of 2026-12-02) + 360 candidates (§8.4, including 7 negative controls and the 6 Market mood rows of 2026-11-21) |
| `research/candidate_indicators.md` / `.csv` | the 331-candidate basket (§8.4) |
| `research/final_pass_additions.md` / `.csv` | 23 final-pass candidates (§8.4) |
| `research/simulations/` | prototype calibration simulation (§10c.6) |

**Specification map.** Sections 7–12, 14, 16, 17, 19 and 20 live in `spec/`. Read the file before the work it covers; do not work from memory of it.
| § | File | Read before |
|---|---|---|
| 7 | `spec/07-scores.md` | any score, weight, calibration, read-out or regime work (phase 1 step 11) |
| 8 | `spec/08-indicators.md` | writing indicator YAMLs (phase 1 step 5); adding any indicator |
| 9 | `spec/09-analog-engine.md` | the event library (phase 1 step 4) and phase 3 |
| 9b | `spec/09b-sectors.md` | phase 3b |
| 9c | `spec/09c-portfolio-risk.md` | phase 3c-i (engine, model portfolios) and 3c-ii (broker and personal positions: the owner's private use only until the legal opinion, §0 decision 4) |
| 10, 10b, 10c | `spec/10-validation.md` | labels, baselines, every test, scorecard, grade and gate report (phase 1 steps 4 and 6–12). The longest and most important file |
| 11 | `spec/11-data.md` | any ingestion work (phase 1 step 3) |
| 12 | `spec/12-ui.md` | phase 5, with `design/` |
| 14 | `spec/14-legal.md` | anything public, any licensed data, the portfolio module |
| 16 | `spec/16-context-2026-11.md` | sanity-checking the first live readings |
| 17 | `spec/17-extensions.md` | only when the owner asks |
| 19 | `spec/19-product-features.md` | the time machine, outcome tables, model portfolios, member rules, past-decline pages, data calendar, plain view, post-decline review, waitlist (phases 3c-i, 4, 5 and 6) |
| 20 | `spec/20-volatility.md` | the volatility forecast, the gap to implied volatility and the level calculator (phase 3d); anything that mentions options |
| log | `spec/decisions.md` | to see why a rule exists; append when a decision changes |

**The build plan doc is partly stale.** It predates the decisions of 2026-11-08 and later: it has no Correction/Bear Risk at 10%/15% and 20%/30%, no sector scores, no §10b/§10c testing rules, treats Portfolio Risk as an extension and may still show a "short interest = squeeze fuel" line (wrong: §8.3). Use it for indicator evidence and source links only.

**Open decisions for the owner.** The build session must not decide these. The default applies until the owner answers.
| # | Decision | Needed by | Default until answered |
|---|---|---|---|
| 1 | Hold out half of the international markets for the frozen test (§10c.3) | phase 1, step 8 (before any indicator is tested) | **Decided 2026-11-19 (owner): held out.** 8 of 15 markets held out by seed 20261119 (`config/markets.yaml`, `reports/markets_v1.md`) |
| 2 | ICE credit-spread history (high-yield, CCC, BBB spreads). FRED has served only a rolling 3 years of these since April 2026; full history needs a licence | phase 2 | run without it: `baa_spread`, `ebp` and `nfci` carry credit; ICE spreads are logged live only, grade U |
| 3 | Production price and index data vendor and display licence (S&P 500, Nasdaq, sector ETFs, constituents). yfinance and Stooq are prototype-only | before any public page | prototype on yfinance/Stooq; nothing shown publicly |
| 4 | Securities-law opinion (§9c, §14; the full list of questions is at the end of §14) | before anyone but the owner uses phase 3c-ii, and before model portfolios, member rules or any paid plan are public | **2026-12-08 (owner): 3c-ii may be built for the owner's own portfolio, private use only.** Model portfolios and member rules built but kept private |
| 5 | Paid or licensed data: about 40 core indicators and 90 candidates need it; another 32 core indicators rely on press reports or manual event flags (registry `cost` column) | case by case from phase 2 | not bought; those indicators stay unbuilt and are listed as "not tested" |
| 6 | Trademark and domain checks for the name | before anything public | name used internally only |
| 7 | Weekly brief: owner approves each issue, or automatic | phase 5 | owner approves each issue |
| 8 | Hosting and monthly budget | phase 5 | owner's machine plus GitHub Actions; no public hosting |
| 9 | Subscription details. **Decided 2026-11-10: one plan, no free tier, a free trial; every signed-in user sees the same thing.** Still open: the price, monthly or yearly first, the trial length, whether a card is taken when the trial starts, and the payment provider (§12 "Subscriptions", §19.12) | before billing is switched on | placeholders in `design/Pricing.dc.html` ($24 a month or $240 a year, 14 days, card at the start); billing built but off |
| 10 | First paying customer: individuals or financial advisers (§19.10, §19.11) | before prices are set | individuals first; the waitlist page records which kind of visitor signs up |
| 11 | Canadian data: S&P/TSX index history and display licence (§19.9) | before the Canadian view | not built; `ca_balanced` model portfolio hidden |
| 12 | An outside security review before paid launch (§15b); it costs money | before billing is switched on | internal OWASP walk-through only |
| 13 | Option-chain data (OptionMetrics or Cboe DataShop) for skew-aware option-priced chances in the level calculator and for volatility outside the S&P 500 (§20.7, §20.9) | after phase 4, if at all | not bought: the calculator uses the Cboe volatility indices and says it ignores skew |

---

## 1. What Second Derivative is

A system that turns about 130 market indicators and 160 sector indicators (plus a 360-candidate test basket; every one has a row in `research/indicator_registry.csv`) into **probability scores tracked over time** (market and sector), plus an **analog engine** that compares today with ~100 past market declines, plus **Portfolio Risk**, which applies all of it to a user's own connected portfolio:

| Score | Question | Target it estimates |
|---|---|---|
| **Correction Risk (CRS)** | Is a sharp drop getting more likely? | P(S&P 500 drawdown ≥10%, or Nasdaq Composite drawdown ≥15%, within 12 months), measured from the as-of date's close |
| ↳ **Bear Risk (BRS)** | Could it become a bear market? | P(S&P 500 drawdown ≥20%, or Nasdaq Composite drawdown ≥30%, within 12 months). Shown directly under Correction Risk on the same card. |
| **Recession Risk (RRS)** | Is the economy rolling over? | P(NBER recession starts within 12 months) |
| **Bottoming (BTS)** | Has the selloff done most of its damage? | P(the episode low is in, or arrives within ~3 months) |
| **Rebound (RBS)** | Has a new uptrend started? | P(new uptrend confirmed: no lower low in 12 months and S&P higher 6 and 12 months out) |
| **Sector scores** (§9b) | Which parts of the market are most at risk? | Per sector: Correction Risk, Relative Risk, Bottoming, Rebound, Relative Opportunity (12 months and 36 months, added 2026-12-02) |
| **Portfolio Risk** (§9c) | What could happen to *my* portfolio? | Distribution of the portfolio's worst drop over 1m/3m/6m/1y; liquidation probability; each holding's behaviour vs market and sector |
| **Volatility outlook** (§20) | How rough will the next weeks be, and is that already in option prices? | S&P 500 realised volatility over the next 9, 30 and 93 days with a likely range; the gap to option-implied volatility; the chance of touching a level by a date, from the model and as priced by options |
| Theme Stress (sub-score) | Is the leading theme (currently AI) cracking? | Now = the AI infrastructure sector's Correction Risk (§9b); **hidden since 2026-12-08** (phase-3b gate not met) |

**Note on Correction Risk and Bear Risk (owner decisions 2026-11-08).** The headline score was "Crash Risk" at 15%/20%; it is now **Correction Risk** (internal id `correction_risk`, abbreviation CRS) at 10% S&P / 15% Nasdaq, with **Bear Risk** (id `bear_risk`, BRS) at 20% S&P / 30% Nasdaq underneath it. 10% declines are common: about 36 S&P 500 declines of 10%+ from 1950 to 2021 (one every ~2 years) and about 10 bear markets of 20%+ (one every ~7 years); about two-thirds of calendar years since 1928 saw a double-digit intra-year drop (Ben Carlson, A Wealth of Common Sense, Jan 2022). So Correction Risk has a high base rate and Bear Risk a low one. Measured on the weekly grid (2026-11-18, `reports/events_v0.md`), the share of 12-month windows that are positive is: Correction Risk 30.8% (1950–1999), 33.1% (1971–1999), 39.0% (1928–1999); Bear Risk 8.8%, 7.9% and 17.3%. These are below the 40–60% and 10–20% first expected, because the label counts a drop from the as-of close, not from a peak reached later in the window. Rules: (1) always show each score's base rate as its "normal level"; (2) Correction Risk means "more or less likely than usual", Bear Risk carries the severe-outcome signal; (3) **Bear Risk ≤ Correction Risk at every date** — fit them jointly (ordered logit on the 0 / 10% / 20% outcome, or two logits with a monotonicity constraint); (4) Bear Risk has few events (~5 S&P bear markets in 2000–2026), so pool training across S&P 500, Nasdaq, MSCI World and other long-history indices where available, show its uncertainty band, and use percentile display if calibration fails the §10b standard.

**The trend is the product, not just the level.** Every score shows its level, 4- and 13-week change, 13-week slope and acceleration, and its streak (consecutive weeks rising/falling). The analog engine answers "which past episodes does today look like, where are we on their clock, and what happened next?" as a weighted range of timing and size, shown as history beside an equal-weight benchmark, not as a forecast (it failed its skill gate, `spec/decisions.md` 2026-12-01).

**Member features (§19).** Around the scores: a time machine (the dashboard as of any past date, then what followed), "when the score was here before" outcome tables that also show how often the market rose instead, model portfolios under stress, a member's own written rules with reminders, one public page per past decline, a data calendar, a plain view for newcomers, and a published review after every 10% decline.

**What it is not:** a buy/sell signal service or a crash-date predictor. It never says which option, strike or expiry to trade, or when to close one (§20.1). It produces calibrated probabilities and ranges. Historically the same warning level has led tops by 1–24 months depending on the indicator.

### Owner context
- Owner is an individual in Ontario, Canada, who wants this to become a real product.
- Owner's standing preference: **do not blindly agree**. Push back with evidence when something is wrong, propose alternatives, and if the owner pushes back, research more rather than folding.
- Nothing produced is investment advice. Keep a "not investment advice" notice in any UI.

---

## 3. Background framework (why the design looks like this)

- **Dalio's debt cycle** is the skeleton: expansion → late-cycle top → decline → bottom/recovery. Dalio's bubble gauge asks six questions: prices high vs traditional measures; prices discounting unsustainable conditions; many new buyers; broad bullishness; purchases financed by leverage; extended forward purchases (capex, inventory). Tops come when tightening meets leverage and high prices ("the more leverage and higher the prices, the less tightening it takes to prick the bubble").
- **Vulnerability vs trigger:** valuation/leverage/positioning say the market is fragile; tightening, credit widening and breadth breakdown say it's being tested. Correction Risk needs both.
- **Recession risk ≠ correction risk.** 1987, 1998, 2022 and 2025 were sharp declines without recessions; 2020 was a recession with almost no warning. Keep the scores separate.
- **Credit leads stocks.** In all 8 major S&P declines since 1997, HY spreads began widening from their low before the equity peak (median lead ~7 months, range 1–13).
- **Most published predictors fail out of sample** (Goyal & Welch 2008). Sign restrictions and forecast combination help modestly (Campbell & Thompson 2008). Design for honesty, not impressiveness.
- **Volatility is the benchmark to beat.** The chance of a 10% drop within a year is mechanically higher when volatility is high, so a model that only repackages volatility adds nothing. Every warning score must beat the volatility-only estimate (§10 baselines).

---

## 4. Architecture

```
1. Data sources  →  2. Ingestion jobs  →  3. Point-in-time store  →  4. Indicator engine
   →  5. Score engine (12 categories → market scores + sector scores + trend + regime)  →  6. Analog engine
   →  7. Portfolio Risk engine (user positions × factor model × conditioned scenarios)
   →  8. Volatility engine (realised-volatility forecast × implied volatility × level calculator, §20)
   →  outputs: Dashboard · Sectors · Volatility · Portfolio · Alerts · Backtest harness (same engines replayed over history)
```

### Tech stack
| Layer | Tool |
|---|---|
| Language | Python 3.11+ |
| Packaging/env | `uv` (or poetry) with `pyproject.toml` |
| Storage | DuckDB + Parquet to start; PostgreSQL/TimescaleDB later if needed |
| Data access | `fredapi` / direct FRED & ALFRED API, `requests`, `pandas`, `yfinance` (prototype only); Ken French CSV zips read directly (no `pandas-datareader`) |
| Math | pandas, NumPy, SciPy (Mahalanobis), statsmodels / scikit-learn (logistic calibration, PCA) |
| DTW | `dtaidistance` or `tslearn` |
| Scheduling | GitHub Actions (cron) or Prefect |
| API | FastAPI |
| UI v1 | FastAPI + Jinja2 templates + htmx, charts as server-rendered inline SVG, built to match `design/` (the designs are plain HTML, so templates can follow them closely). Streamlit only for internal research views in phases 1–4. Next.js/React later if needed |
| Calendars, statistics | `exchange_calendars` (NYSE trading days), `arch` (bootstraps, SPA, MCS) |
| Tests/lint | pytest, hypothesis (property tests), ruff, mypy; Playwright and axe for the web app (phase 5) |
| Accounts and security | `argon2-cffi` (passwords), server-side sessions, `pydantic-settings` (configuration), `structlog` (logs), `pip-audit` and gitleaks in CI; the payment provider's hosted checkout (§0 decision 9). Standards in §15b |
| Alerts | email first; push later |

### Repository layout
```
second-derivative/             # repo name (hyphen); Python package is second_derivative (underscore)
  CLAUDE.md
  pyproject.toml
  .env.example                 # FRED_API_KEY=..., etc. Never commit secrets.
  config/
    indicators/*.yaml          # one file per indicator (schema in §6)
    categories.yaml            # category list + weights per score (§7)
    scores.yaml                # score targets/labels, calibration limits
    regime.yaml                # state machine thresholds (placeholders until frozen)
    events_manual.yaml         # append-only manual event flags and press-sourced numbers (§5 conventions)
    publication_lags.yaml      # lags for series without vintages
    model_portfolios.yaml      # fixed public portfolios (§19.3)
    volatility.yaml            # windows, model ladder, parameter limits, calculator grid (§20)
    glossary.yaml              # one-sentence definition of every term shown on a page (§19.7)
    events.yaml                # generated event library metadata (or parquet)
    sectors/*.yaml             # one file per sector (§9b): series/basket rule, history proxy, threshold, layers, exposures
  src/second_derivative/
    ingest/                    # fred.py, alfred.py, ebp.py, shiller.py, finra.py, cftc.py,
                               # aaii.py, naaim.py, ici.py, french.py, prices.py, cboe.py
    store/                     # schema.py, asof.py (the ONLY way to read data)
    indicators/                # registry.py, transforms.py, normalize.py
    scores/                    # category.py, composite.py, calibrate.py, trend.py, regime.py
    analog/                    # events.py, library.py, snapshot.py, trajectory.py, forecast.py, diff.py
    sectors/                   # registry.py, baskets.py (point-in-time membership), labels.py, model.py (3-layer panel), analog.py
    backtest/                  # harness.py, labels.py, metrics.py, baselines.py, report.py
    validation/                # §10b/§10c: metrics.py, bootstrap.py, tests.py, events.py, grade.py, report.py,
                               # montecarlo.py, surrogates.py, cv.py, score.py, simulation_study.py, compare.py, discovery.py
    portfolio/                 # §9c: adapters/, positions.py, factor_model.py, simulate.py, margin.py, report.py
    volatility/                # §20: realised.py, models.py, forecast.py, implied.py, touch.py, evaluate.py, report.py
    api/                       # FastAPI app
    alerts/
    accounts/                  # sign-up, sessions, plans, billing webhooks, data export and deletion (§15b)
    rules/                     # member-written rules and their triggers (§19.4)
  app/                         # web UI: Jinja templates, static files (phase 5); research_app/ = optional Streamlit views
  spec/                        # detailed specification by section (map in §0), decisions log
  research/                    # indicator_registry.csv (all ids), candidate basket (§8.4), simulations
  design/                      # page designs (.dc.html), visual spec only (§12)
  notebooks/                   # exploration only; nothing production lives here
  reports/                     # backtest outputs, frozen-commit records
  data/                        # gitignored (raw/, parquet/, second_derivative.duckdb)
  tests/
  docs/                        # data-inventory.md, generated OpenAPI document
  CHANGELOG.md, SECURITY.md
  .github/workflows/           # ingest-daily.yml, ingest-weekly.yml, ci.yml
```

---

## 5. Point-in-time store

Single table for raw observations:

```sql
CREATE TABLE observations (
  series_id      TEXT,        -- e.g. 'fred:T10Y3M', 'finra:margin_debt'
  period_date    DATE,        -- the period the value describes
  available_at   TIMESTAMP,   -- when it became public (vintage date or period_date + lag)
  value          DOUBLE,
  vintage        DATE,        -- ALFRED realtime_start where applicable, else NULL
  source         TEXT,
  ingested_at    TIMESTAMP,
  PRIMARY KEY (series_id, period_date, available_at)
);
```

- `asof(series_id, as_of_date)` returns, for each `period_date`, the latest value with `available_at <= as_of_date`. **All engine code reads through this function.**
- Derived tables (indicator values, scores, analog outputs) are cached per as-of date with the code version.
- Revised series (e.g., Fed EBP revises its whole history monthly): store every download as a new vintage.
- The store keeps timestamps as naive UTC (no daylight-saving ambiguity) and `asof()` returns them in America/New_York. Writes never change a stored row: re-sending the same row is a no-op, a different value for the same key is an error.

### Conventions (apply everywhere)
- **Clock and calendar.** All timestamps in America/New_York. Trading days come from the NYSE calendar. "Weekly" means the last NYSE trading day of the week (usually Friday). "As of date D" means data with `available_at` ≤ 18:00 ET on D; a release after 18:00 counts for the next day.
- **Prices.** Market labels and market indicators use index closing prices (price return). Sector labels, Relative Risk and all portfolio work use total-return series (adjusted closes; French industry returns are total returns). Never mix the two inside one calculation. The Nasdaq Composite starts in 1971; before that the Correction and Bear Risk labels use the S&P 500 alone.
- **Missing and stale data.** Each indicator has `max_staleness_days` (default 3× its normal release gap). Age is counted in calendar days from the first publication of the newest period (New York date), so a revision of an old period never makes a stopped series look fresh. Within that limit the last value is carried forward; beyond it the indicator is dropped from its category for that date and the others are reweighted. A category with no usable indicator is dropped and the remaining categories renormalised. Every score stores `coverage` = the share of prior weight that was present and fresh: below 70% the score shows "reduced inputs", below 50% it is not published for that date. The backtest follows the same rules (indicators enter when their history starts), so past scores have the coverage they would really have had.
- **Model-based series with look-ahead.** Indices that are re-estimated over their whole history (NFCI, EBP, CFNAI, GSCPI, any PCA- or factor-based index) contain future information for dates before their stored vintages begin. Mark them `lookahead_risk: true`. They may be used, but their training grade is capped at B, their scorecards say so, and every gate report shows the composite both with and without them.
- **Company filings.** Values from SEC filings (capex, cash flow, revenue retention) take `available_at` from the filing's acceptance time (EDGAR submissions / `companyfacts` API), never the fiscal period end.
- **Manual event flags** (policy events, capex guidance, regulatory actions) live in one append-only file, `config/events_manual.yaml`: `event_date`, `entered_at`, `sectors`, `direction`, `rule_id`, `source_url`, `entered_by`. `available_at` = `entered_at`. Entries added with hindsight carry `backfilled: true` and are excluded from every test, so flag-based indicators start at grade U and can only earn a grade from flags entered in real time. The rule for what counts as an event is written in the indicator's YAML before the first entry.
- **Press-sourced numbers** (prime-broker leverage, fund-manager cash) use the same file; `available_at` = the article's publication date. Expect grade U for a long time.

---

## 6. Indicator specification (YAML)

Every indicator is one YAML file. Required fields:

```yaml
id: hy_oas_off_trough
name: High-yield spread widening off its 12-month low
category: credit                       # one of the 12 categories in §7
source:
  provider: fred                       # fred | alfred | fed_ebp | shiller | finra | cftc | aaii | naaim | ici | french | prices | cboe | sec | manual
  series: BAMLH0A0HYM2
  frequency: daily
  vintages: false
  publication_lag_days: 1
  history_start: 1996-12-31            # note: FRED now serves only ~3 years of ICE series; see license note
transform:
  type: distance_from_rolling_min      # see transform list below
  window_days: 252
scope: market                          # market | sector_generic | sector_specific
sectors: []                            # for sector_specific: e.g. [semis, ai_infra]; empty for market/sector_generic
feeds:                                 # FIXED signs; calibration cannot flip them
  correction_risk: +1
  recession_risk: +1
sector_feeds: {}                       # optional per-sector signs, e.g. {energy: {sector_correction_risk: -1}}; overrides `feeds` for that sector
thresholds:
  - {name: warning, value: 0.75, unit: pct_points, note: "rising off a very low trough"}
phase_tags: [top, decline]
min_history_months: 60                 # excluded from scores until this much history exists
max_staleness_days: 5                  # carry-forward limit (§5 conventions); default 3× the normal release gap
lookahead_risk: false                  # true for re-estimated model-based series (§5 conventions)
evidence: "Credit spreads widened before all 8 major S&P peaks since 1997 (median lead 7 months)."
citation: "Eco3min HY spread dataset; Investing.com on bear markets vs corrections"
license_note: "ICE data: raw values may not be redistributed without ICE permission."
status: mvp                            # mvp | phase2 | experimental | paid
tier: A                                # A published | B plausible | C wild | P combination | M meta (§10b.10)
family: credit                         # testing family for FDR control
hypothesis: "Spreads widen as lenders price rising default risk before equity peaks; CRS +."   # written BEFORE testing
combination: null                      # for tier P: {form: ratio|spread|zproduct|and_quintile|divergence|conditional|meta, components: [...], rule: "..."}
primary_target: {score: correction_risk, horizon_months: 12, statistic: auc}   # §10c.2: the only target the headline Accuracy Score uses
timing: leading                        # leading | coincident (§10c.2); coincident indicators are graded on detection speed
role: trigger                          # vulnerability | trigger | confirmation; default = its category's role (§7)
```

Category ids (§7): `credit`, `liquidity`, `monetary`, `valuation`, `earnings`, `leverage`, `breadth`, `sentiment`, `theme`, `macro`, `consumer_global`, `insiders`. File name = `config/indicators/<id>.yaml`, with ids from `research/indicator_registry.csv`.

Supported transforms (implement in `transforms.py`): `level`, `change` (N periods), `pct_change`, `yoy`, `distance_from_rolling_min`, `distance_from_rolling_max`, `drawdown`, `zscore_rolling`, `above_ma` (price vs N-day MA), `ma_cross_count`, `ratio` (two series), `spread` (two series), `excess_over` (e.g., margin-debt yoy minus S&P yoy), `streak`, `count_in_window` (e.g., 90% down days in 30 days), `detrend` (for short interest), `custom` (named Python function for complex ones: GSADF, absorption ratio, VRP, industry run-up, sentiment PLS).

Normalization (`normalize.py`): expanding-window percentile of the transformed value vs that indicator's own history **up to the as-of date**, oriented so 100 = more of what the score measures. Also emit binary threshold flags.

---

## 13. Build roadmap and gates

The holdout (US 2000–2026 and the held-out markets) is opened once, in phase 4 (§2 rule 3). Every gate before that uses pre-2000 data.

| Phase | Weeks | Deliverables | Gate |
|---|---|---|---|
| 1. Foundations and prototype | 1–8 | Repo scaffold; store + `asof`; conventions (§5); MVP ingestion (§8.1); labels and event library v0; transforms; **validation module (§10b, §10c) with the simulation study (M7) run and hurdles frozen; held-out markets assigned by seed**; baselines (§10); Correction Risk + Bear Risk on pre-2000 data | **Pre-2000 walk-forward: Correction and Bear Risk beat the base rate and the volatility-only estimate (log loss, Diebold-Mariano p < 0.10); every MVP indicator has a training scorecard; negative controls fail; the no-look-ahead property test passes.** If the gate fails: stop and report (kill criteria below). |
| 2. Pipeline and basket | 9–14 | Automated jobs and vintages; Recession, Bottoming and Rebound scores; trend metrics; score read-outs (§7); regime machine; phase-2 free indicators; wave 1 of the candidate basket (pre-registered, §10b.10) | Data health green for 2 weeks; each score beats its baselines in pre-2000 walk-forward or is switched to percentile display; graveyard report produced |
| 3. Analog engine | 15–18 | Event library (all tiers + near misses); snapshot + DTW matching; forecast; decline type; difference report | Leave-one-episode-out on pre-2000 episodes: 80% ranges cover about 80%; beats the base-rate analog forecast |
| 3b. Sector scores | 19–23 | Sector YAMLs and point-in-time baskets; French-industry history; generic sector layer; sector-specific indicators (free sources first); pooled 3-layer model; sector labels with frozen T_s | Pre-2000 walk-forward on the industry history: sector Correction Risk beats each sector's 200-day rule and base rate in most sectors; sectors that fail are shown as "experimental" or hidden |
| 3c-i. Portfolio engine and model portfolios | 24–27 | Asset mapping and ETF look-through; factor model; conditioned scenario engine; margin and liquidation model on the leveraged model portfolio; market drawdown outlook (§7); the fixed model portfolios (§19.3). No broker connection and no personal data | Unconditioned engine passes Kupiec/Christoffersen coverage tests at 1m–1y; conditioned engine passes them on pre-2000 industry-and-bond portfolios. Pages stay private until the lawyer confirms model portfolios are general information |
| 3c-ii. Personal Portfolio Risk | 28–31 | **The owner's private use only until the legal opinion (§9c, §14; owner 2026-12-08).** `BrokerAdapter` (IBKR read-only + CSV import); personal positions; relative-movement analysis; margin from the broker | Margin model matches broker figures within tolerance; zero calls to order tools (tested); §15b brokerage rules verified |
| 3d. Volatility outlook | 32–34 | Realised-volatility estimators; the model ladder (§20.3); forecasts with a likely range at 9, 30 and 93 days; the Cboe implied indices and the gap; the level calculator on the §9c path engine; the record report. No trade suggestions of any kind (§20.1) | Pre-2000 walk-forward: the published model beats EWMA and GARCH at every horizon (QLIKE, Diebold-Mariano p < 0.10); the 80% range passes its coverage tests; the comparison with implied volatility is reported whatever it shows (`reports/volatility_gate.md`). A horizon that does not beat implied volatility is published as implied volatility and labelled |
| 4. Freeze and holdout | 35–38 | `git tag frozen-v1`; open the holdout once for everything (market scores, sectors, analogs, volatility forecasts, portfolio engine on the model portfolios); full-history walk-forward; robustness; all scorecards, Accuracy Scores and grades; outcome tables (§19.2); report; then the production refit (`production-v1`, §10 protocol 6) | Owner reviews the report and chooses: launch path, narrower product, or stop |
| 5. Web app, accounts and alerts | 39–46 | Web UI matching `design/` (§4 tech stack) to the standards in §15b and §15c; API; alerts; every page in §12; accounts, plans and billing built but switched off (§12 "Subscriptions"); the §19 features (time machine, outcome panel, member rules, past-decline pages, data calendar, plain view); the volatility pages (§20.8); changelog | Owner sign-off; OWASP walk-through in `reports/`; accessibility and colour-blind checks pass |
| 6. Live tracking | Month 11+ | Append-only live log; monitoring (§15d); monthly live-versus-backtest comparison; post-decline reviews (§19.8) | ≥3–6 months live before any paid launch |

3c-ii does not wait for the legal opinion when it is for the owner's own portfolio (owner, 2026-12-08); the opinion is still needed before anyone else connects a portfolio or sees those pages. Its 2000–2026 validation uses the scores published by the single holdout run in phase 4, so no second opening is needed.

**Waitlist page (§19.11).** Not a phase: it can be built in a day at any time once the name is cleared (§0 decision 6), and it shows no real data.

**Owner tasks in parallel:** the §0 decisions, above all the securities-law opinion (needed before anyone but the owner uses phase 3c-ii, and before model portfolios or member rules are public) and the data-vendor choice (needed before anything public).

### Phase 1 work breakdown
One PR-sized step each. Show the owner after steps 4, 9 and 13.

| # | Step | Done when |
|---|---|---|
| 1 | Scaffold: `pyproject.toml` (uv), ruff, mypy, pytest, CI, `.env.example`, package skeleton (§4) | CI green on an empty test |
| 2 | Store: `observations`, `asof()`, vintages; conventions module (calendar, weekly grid, staleness, coverage) | No-look-ahead property test passes on synthetic data with revisions |
| 3 | Ingestion v0: FRED/ALFRED client with vintages, prices, Shiller, Fed EBP, Cboe, French; data-health checks; if the sandbox blocks the network, write the jobs and have the owner or GitHub Actions run them (§11) | `reports/data_readiness.md` reproduces the §11 readiness table from real downloads: history start, vintages found, row counts, gaps |
| 4 | Labels and event library v0: CRS/BRS/RRS labels, drawdown episodes, base rates at 1/3/6/12 months | `reports/events_v0.md` lists every episode from prices (replacing the from-memory depths in §10) with the base rates. **Show owner.** |
| 5 | Transforms, normalisation and YAML loader for the §8.1 indicators | One fixture test per transform; YAMLs validate against the §6 schema |
| 6 | Validation core: metrics, bootstraps (M1), purged walk-forward, CPCV, leave-one-episode-out | Unit tests against hand-computed fixtures |
| 7 | Monte Carlo: M2, M3 (IAAFT, multivariate), M4, M5, M6 controls | Positive controls pass and negative controls fail on synthetic data |
| 8 | Simulation study M7 with the real event counts and each indicator's real persistence, including regime-switching nulls; **freeze the hurdles; assign held-out markets by seed** (§0 decision 1) | `reports/m7_v1.md`: test size at or below nominal, realised false discovery rate ≤ 10%, bootstrap coverage, noise line; hurdles and seed committed |
| 9 | Baselines (§10): base rate, volatility-only, drawdown state, 200-day rule, yield curve, Baa spread, each with a scorecard | `reports/baselines_v1.md`. **Show owner.** |
| 10 | Training scorecards, Accuracy Scores and grades for the MVP indicators; graveyard v0 | Every §8.1 indicator has a scorecard from training samples only |
| 11 | Composite: categories, weights, joint Correction/Bear calibration (ordered logit), coverage, attribution. **Since 2026-11-21: percentile display, no calibration** (`spec/decisions.md`) | Contributions sum to the score change (property test); Bear Risk ≤ Correction Risk applies only once the scores are probabilities |
| 12 | Phase-1 gate report: pre-2000 walk-forward of Correction and Bear Risk against the baselines, with and without `lookahead_risk` indicators | `reports/phase1_gate.md` |
| 13 | **Show owner. Stop until the owner approves phase 2.** | — |

### Phase 2 work breakdown
One PR-sized step each (steps may take several PRs). The phase-2 gate is in the roadmap table above.

| # | Step | Done when |
|---|---|---|
| 1 | Wave 1 of the candidate basket and Market mood pre-registered in batches (nothing tested until all are in); negative and positive controls built into every scorecard run; one scorecard run over the MVP, margin and wave-1 indicators | `reports/scorecards_v2.md`: controls behave (negatives fail at chance, positives pass). **Done 2026-11-25** |
| 2 | Recession, Bottoming and Rebound scores from the graded indicators (§7), each in percentile or probability display as its evidence allows | Pre-2000 walk-forward of each score against its baselines (§10) |
| 3 | Trend metrics and score read-outs (§7): level, 4- and 13-week change, slope, acceleration, streak | Property tests; read-outs reproduce from cached as-of outputs |
| 4 | Regime machine (§7, `config/regime.yaml`) | Thresholds frozen on pre-2000 data; states listed for every pre-2000 episode |
| 5 | Automated jobs (daily and weekly ingestion, run records, failure email) and vintages | Data health green for 2 consecutive weeks |
| 6 | Graveyard report and the phase-2 gate report | `reports/graveyard_v1.md` and `reports/phase2_gate.md`. **Show owner** |

### Phase 3 work breakdown
One PR-sized step each (written 2026-11-27, before any matching code; spec/09). Everything runs on pre-2000 data and the cached weekly score outputs (`data/derived/scores/`); the holdout is not opened. Expect weak matches: the scores the analogs compare are percentile composites of mostly grade-U indicators (`reports/graveyard_v1.md`), so the gate may fail, and that result is reported as it is.

| # | Step | Done when |
|---|---|---|
| 1 | Event library v1: every 5%+ decline from S&P 500 highs since 1928, the 10% zigzag legs, the Nasdaq Composite from 1971 (MSCI World and KOSPI only if free history exists); each episode's peak, trough, recovery, depth, tier, durations and recession flag; its weekly history of the scores and category scores from 104 weeks before the peak to 52 weeks after the trough, read from the cached as-of outputs; trigger tags (rate shock, credit, oil, theme bubble, exogenous shock, policy, recession) in `config/episode_tags.yaml`, one cited source per tag, entered with hindsight and marked so; near misses: Correction Risk at or above the frozen fragile cut-off (70th percentile, `config/scores.yaml`) for 13+ weeks with no 10% decline in the next 12 months | `reports/events_v1.md` lists every episode, leg and near miss with its record. **Show owner** (the tags are judgment) |
| 2 | Snapshot match: category scores (+ the few raw indicators of spec/09) as percentiles; Mahalanobis distance with the covariance from weeks known as of the match date; similarity 0-100; clock position = best-matching episode week | Fixture tests against hand-computed distances; property test: truncating data after the as-of date changes nothing |
| 3 | Trendline match: banded DTW (Sakoe-Chiba, ±25%) over the last 26 and 52 weeks of the score paths, written in NumPy (no new dependency for ~30 lines); aligned position and speed ratio | DTW against hand-computed fixtures; band and speed-ratio edge cases |
| 4 | Forecast, quality gauges, decline type and difference report. Targets fixed now: from the as-of close, the further decline to the lowest close within 12 months and the weeks until it, the weeks to recovery, and P(a further 10% / 20% fall within 6 and 12 months); read at each match's clock position, adjusted by speed ratio, never past the episode's end; similarity-weighted median with 50% and 80% ranges; at least 3 matches shown, or "no close historical match" | Unit and property tests; `uv run sd analog --as-of` prints a forecast for any pre-2000 week |
| 5 | Phase-3 gate report. Leave-one-episode-out over the pre-2000 S&P 500 episodes (episodes overlapping the left-out window purged). The blend weight and minimum similarity are chosen from a small grid fixed in the code before the run, inside the training folds only. **Coverage:** the 80% ranges contain the outcome in 70-90% of left-out weeks, and the 95% episode-bootstrap interval of coverage contains 80%. **Skill:** mean pinball loss (10th, 50th, 90th percentiles) below the base-rate analog forecast's (every episode week equally weighted, no matching), one-sided Diebold-Mariano p < 0.10 with episode blocks | `reports/phase3_gate.md`. **Show owner.** If it fails: report, and the owner chooses (kill criteria) |

### Phase 3b work breakdown
One PR-sized step each (written 2026-12-01, before any sector code; spec/09b, §10). Everything runs on pre-2000 data; the holdout is not opened. History comes from the Ken French 49-industry returns (total returns, daily from 1926, already ingested); live sector ETFs and baskets wait on the vendor decision (§0 decision 3) and are not built here. Expect weak results: the market layer is the market category scores, whose indicators are mostly grade U (`reports/graveyard_v1.md`), and the 200-day rule is a hard bar. Plan the controls and the kill path up front.

| # | Step | Done when |
|---|---|---|
| 1 | Sector configs and history: `config/sectors/<id>.yaml` for the §9b sectors (name, French industries, live series noted but not built, threshold, layers). Ingest French "average firm size" (same monthly file) so a multi-industry sector is value-weighted with last month's weights; an industry counts only from the month it has 10+ firms. Sector total-return series from 1926; T_s by the §9b rule on 1950-1999 volatility, frozen in YAML; labels: sector Correction Risk at T_s and at 10%, Relative Risk (against the French market total return), sector Bottoming and Rebound (§10 definitions); per-sector declines of T_s/2+, base rates at 1/3/6/12 months, recession sensitivity. `ai_infra` and `big_tech` have only loose proxies (Chips + Hardw; Hardw + Softw + BusSv): listed, marked experimental, not tested. French data used for internal research and backtests only, never shown raw (owner, 2026-12-01) | `reports/sectors_v1.md` with each sector's threshold, events and base rates. **Show owner** (thresholds are frozen from here) |
| 2 | Generic sector layer, pre-registered (YAMLs with fixed signs per sector before any test): from sector prices only: vs 200-day average and days below, drawdown from the 52-week high, relative strength against the market at 3/6/12 months, net run-up over 2 years with volatility and acceleration (reuse `industry_runup`), GSADF bubble flag, volatility paradox. The rest of the §9b generic list (constituent breadth and correlation, short interest, ETF flows, option volatility, insiders, sector credit, valuation, revisions) has no free pre-2000 history: listed "not tested" | YAMLs validate; one fixture test per new transform; property test that truncating data after the as-of date changes nothing |
| 3 | Sector-specific layer, free sources only: check every §9b sector-specific registry row's source and first date (the registry's `history_start` is empty) and record them; pre-register those with free history starting by 1990 (ALFRED vintages where revised, publication lags otherwise); ingest the missing FRED series; paid, press and manual-flag rows stay "not tested" (§0 decision 5, ask before buying) | Registry `history_start` filled for the sector rows; YAMLs validate; `reports/data_readiness.md` regenerated |
| 4 | Sector training scorecards: every pre-registered sector indicator against its sector's labels (Correction Risk at T_s, Relative Risk), discovery = US 1970-1989 pooled across sectors (§10c.3 "sector panels"), replication = 1990-1999 and pre-1970; frozen hurdles (`config/hurdles.yaml`), BH within tiers, negative and positive controls built into the run | `reports/sector_scorecards_v1.md`: controls behave; every indicator graded or listed as not tested |
| 4b | Second sector batch (owner, 2026-12-02): labels for Relative Opportunity (beat the market by 10+ points over 12 months) and Long-run Relative Opportunity (20+ points over 36 months); crowding and valuation indicators from free data first (French industry net issuance, number of firms, market-value share, dividend yield, book-to-market against the market; sector trading volume and option activity where free history exists), pre-registered with fixed signs for every sector score, including signs of the existing generic indicators for the two new scores; paid sources listed with prices, not bought | `reports/sector_scorecards_v2.md` from a run of its own: controls behave; every new indicator and every new score test graded or listed as not tested |
| 5 | Sector scores: three layers (market category scores with the per-sector exposure signs in YAML; generic; sector-specific), prior weights 40/30/30, average within layers first, the §5 coverage rules; **percentile display by default** (as the market scores), a probability only where a pooled-panel calibration meets the §10b standard and the sector has 8+ positive training events; Relative Risk, Bottoming and Rebound the same way; the consistency check against market Correction Risk logged; weekly outputs cached like the market scores | Property tests (no look-ahead, contributions sum to the change, coverage); outputs reproduce from the cache |
| 6 | Phase-3b gate report: pre-2000 walk-forward per sector of sector Correction Risk (mapped to a probability inside the training window only, as in the phase-1 gate) against the sector base rate, the sector 200-day rule and market Correction Risk x sector beta (§10 baselines): log loss, one-sided Diebold-Mariano p < 0.10. "Most sectors" = more than half of the tested sectors | `reports/phase3b_gate.md`; sectors that fail are listed for the owner to show as "experimental" or hide. **Show owner** (kill criteria if it fails) |
| 7 | Sector analogs, shown as history (owner, 2026-12-01): per-sector event library (declines of T_s/2+ from step 1, each with its weekly history of the sector layer scores); the same snapshot and trendline matching as the market (`analog/snapshot.py`, `analog/trendline.py`) on the sector scores; the closest matches and what followed each, beside the equal-weight benchmark, labelled "no forecast skill" as the market analogs are. Not tested for skill: the market version failed its gate, and the sector version is not presented as a forecast | Unit and property tests (no look-ahead, one match per calendar week); `uv run sd analog --sector <id> --as-of` prints the matches for any pre-2000 week |

Not in phase 3b: live sector ETFs and baskets (vendor decision), anything paid.

### Phase 3c-i work breakdown
One PR-sized step each (written 2026-12-08, before any portfolio code; spec/09c, §19.3, `spec/decisions.md` 2026-12-08). The engine runs on index and bond proxies from free data already in the store; no broker, no personal data. Everything that is tested is tested on pre-2000 data; the 2000-2026 check of the engine waits for the single holdout opening in phase 4 (§2 rule 3). Expect the conditioned engine to add nothing: the scores it would condition on failed their gates.

| # | Step | Done when |
|---|---|---|
| 1 | Return histories and the model portfolios: `config/model_portfolios.yaml` (the §19.3 table; `global_6040` and `ca_balanced` listed but hidden: no free MSCI World or TSX history, and "else US" would only repeat `us_6040`); daily total-return proxies read through `asof()`: S&P 500 (Yahoo close plus Shiller's monthly dividend accrued daily), Nasdaq Composite (price only, no free dividends; labelled), 10-year Treasury (a par bond repriced daily on the Fed's fitted zero curve, from 1961-06), the 3-month bill (FRED, from 1934) for the loan; portfolio returns with monthly rebalancing; `us_equity_150` borrows 50% at the 3-month bill + 1.5 points (an assumption, labelled), leverage reset monthly | Fixture tests (hand-computed rebalancing, leverage, bond repricing); no-look-ahead property test; `uv run sd portfolio history` prints each portfolio's yearly returns and worst drawdowns |
| 2 | Unconditioned scenario engine (filtered historical simulation): each factor's daily returns divided by their EWMA volatility (lambda 0.94) as known on the as-of date; stationary block bootstrap (mean block 21 trading days) of the joint standardised returns, rescaled by today's EWMA volatility and updated along each path so volatility clusters; 10,000 paths, seeded; outputs at 21/63/126/252 trading days: worst drawdown (median, 75th, 90th, 95th percentiles), P(worst drawdown >= 10/20/30/50%), the average of the worst 5%, the end-of-horizon return, Monte Carlo standard errors. Also the §7 market drawdown outlook (the engine on the S&P 500 alone) | Unit tests (fixed seed reproduces; quantiles ordered; worst drawdown >= minus the end return; an i.i.d. case against its closed form); no-look-ahead property test; `uv run sd portfolio --as-of` prints every shown portfolio |
| 3 | Margin and liquidation on `us_equity_150`: maintenance 25% of long value (FINRA minimum) and a house-stress 40%; excess liquidity; the S&P 500 fall that brings excess liquidity to 10% of the requirement (warning) and to 0 (liquidation), in closed form; an intraday adjustment from the S&P 500's daily low against its close (real lows from 1962); liquidation probability by horizon from the paths, normal and stress | Closed-form fixtures; property tests (the liquidation move shrinks as leverage or the requirement rises; intraday breaches counted) |
| 4 | Stress replay: each S&P 500 decline of 10%+ in the event library (and the 1987 crash day by day) applied with its actual daily returns to today's model portfolios: worst drawdown, and for `us_equity_150` breach yes/no, the day of breach and the lowest excess liquidity | Fixture test on a hand-built path; the table prints for every episode the proxies cover |
| 5 | Phase-3c-i gate report, test design fixed in `spec/decisions.md` before any run: the unconditioned engine at month-end origins before 2000 (each portfolio from 3 years after its data start), non-overlapping origins per horizon; per portfolio and horizon, Kupiec (frequency) and Christoffersen (independence) tests of the 90th-percentile worst drawdown being exceeded (95th reported); pinball loss against a volatility-scaling benchmark reported. Then the conditioned variant (bootstrap blocks reweighted so the simulated 12-month P(S&P 500 -10%) matches Correction Risk's walk-forward probability, as mapped in the phase-1 gate, and toward periods with a similar stock-bond correlation), on the same origins: shown only if it passes coverage and beats the unconditioned engine's pinball loss (one-sided Diebold-Mariano p < 0.10) | `reports/phase3c_gate.md`. **Show owner.** A portfolio or horizon that fails coverage is listed for the owner (kill criteria) |

Not in phase 3c-i (moved to 3c-ii, where holdings exist): asset mapping and ETF look-through, the per-holding relative-movement analysis, crypto, options, futures and FX factors. The model portfolios hold index proxies, so none of these has an input yet. Pages stay private (phase 5, and §19.3's legal note before anything public).

### Phase 3c-ii work breakdown
One PR-sized step each (written 2026-12-09, before any 3c-ii code; spec/09c, §15b "Brokerage and portfolio data", `spec/decisions.md` 2026-12-09; owner approved Claude's recommendations the same day: personal data never in git, Flex reports for access, `cryptography` for encryption at rest, ETF look-through deferred). **The owner's private use only** (§0 decision 4): one user, on the owner's machine, nothing shown to anyone else. Owner's scope (2026-12-09): every account is at Interactive Brokers (registered, no margin, and margin); file import and a read-only connection from the start; US and Canadian stocks and ETFs, options, crypto, bonds and futures. One parser reads IBKR's Flex query report; it arrives either as a file the owner downloads (no credentials anywhere) or fetched by the Flex Web Service with a read-only token. Steps 1-6 give a usable read-out for stocks, ETFs and cash in both currencies; steps 7-9 add the other asset types one at a time.

Rules for every step: personal data (positions, balances, account ids, outputs computed from them) lives only under `data/private/` (gitignored), encrypted at rest with a key from `.env`; it never enters `reports/`, logs, test fixtures, issues or PR text (tests use made-up accounts); the broker client has no order, transfer or instruction method and a test proves it (§2 rule 11); every broker call goes to an append-only audit log. The engine is the 3c-i unconditioned engine (the conditioned variant was not adopted) and every drawdown figure carries the 3c-i exceedance note (owner, 2026-12-09). Nothing here is tested on 2000-2026 before phase 4 (§2 rule 3); per-holding statistics on recent prices are description, not a tested forecast, and are labelled so.

| # | Step | Done when |
|---|---|---|
| 1 | Private store and Flex file import: `docs/data-inventory.md` (each personal item, why, where, how long); a Flex query defined with the owner (open positions, cash, net asset value, and the maintenance requirement and excess liquidity per account if Flex carries them: checked against IBKR's Flex reference at build time); `BrokerAdapter` protocol (`get_positions`, `get_balances`, `get_margin`; no option chain: §0 decision 13) with `FlexFileAdapter` reading a downloaded report (account ids hashed, account type, ticker, exchange, currency, quantity, price, asset class, option and bond fields); encrypted snapshot per import (one new dependency, `cryptography`, Apache/BSD: standard authenticated encryption); `sd positions import <file>`, `sd positions show`, `sd positions delete` (removes every snapshot and derived file) | Fixture tests on made-up accounts: round trip, bad rows rejected with the row number, wrong key fails loudly, delete leaves nothing; a test that no log line contains a position, quantity or account id |
| 2 | IBKR fetch: the Flex Web Service fetches the step-1 report with a read-only token (it can only fetch reports) into the same parser; if Flex lacks the margin figures, those alone come from the Web API's read-only account-summary endpoint through the owner's local gateway. Token or session only in `.env`/memory, never logged or stored in the repo; each call in the append-only audit log (when, endpoint, result, no payload) | Tests with recorded made-up responses, no network; a test that the module names no order, transfer or instruction endpoint and the adapter has no such method; one live read by the owner, result compared by eye with the broker's screen |
| 3 | Holding histories and factors: daily prices for each held ticker (yfinance, private prototype use, §0 decision 3), raw files stored with checksum and read through `asof()`; factors: S&P 500, TSX Composite, the holding's sector (SPDR sector ETFs; French industries before they exist), 10-year yield, `baa_spread`, BTC, USD/CAD (FRED); base currency CAD with USD/CAD as a factor; mapping table (ticker to asset class, listing country, sector) with manual overrides in `data/private/` | Fixture tests (currency conversion, splits, missing days); no-look-ahead property test; `sd positions factors` lists each holding's mapping and history start |
| 4 | Relative-movement analysis (per holding): beta to the market and to the sector's excess return with shrinkage toward the sector average, downside beta, crisis beta (market declines of 10%+ in the event library it lived through), up/down capture, its drawdown in each such episode, idiosyncratic volatility; ETFs by their own return history (issuer look-through deferred: it only adds the sector breakdown); one plain sentence per holding | Fixture tests against hand-computed betas and capture ratios; shrinkage pulls short histories toward the sector; `sd positions relative` prints the table |
| 5 | Personal drawdown outlook: the 3c-i engine on factor paths, each holding = factor betas + Student-t idiosyncratic draws, revalued in CAD; per account and combined; 1m/3m/6m/1y worst-drawdown percentiles, P(10/20/30/50%), the average of the worst 5%, risk share per holding (Euler allocation of that average), concentration (top-5, Herfindahl); the exceedance note | Fixture tests (one holding with beta 1 and no residual reproduces the index outlook; shares sum to the total; currency case by hand); `sd positions outlook` |
| 6 | Margin on the owner's margin accounts: calibrate to the broker's reported maintenance requirement at 0% shock (IBKR's figures, steps 1-2); registered accounts have none; falls in the S&P 500, TSX and each large holding that bring the warning (excess liquidity 10% of the requirement) and liquidation, normal and house-stress; liquidation probability by horizon with the intraday adjustment; stress replay of the event library's declines on today's holdings (factor proxies before a holding existed, labelled) | **Gate part 1:** tolerance fixed in `spec/decisions.md` before any comparison; model maintenance at 0% shock against the broker's on every snapshot the owner has; fixture tests as 3c-i step 3 |
| 7 | **Moved to extensions (owner, 2026-12-17: only stocks held; spec/17 §17.1).** Options: Black-Scholes revaluation along the paths with implied volatility from the broker (else the VIX level scaled, labelled), rising as the market falls by the historical VIX-on-S&P relationship; skew ignored and said so; never a suggestion (§20.1) | Closed-form fixtures (put-call parity, deep in/out of the money, expiry inside the horizon); the margin calibration of step 6 holds with options in the account |
| 8 | **Moved to extensions (owner, 2026-12-17: only stocks held; spec/17 §17.1).** Bonds and futures: bonds by duration and convexity on the 10-year yield change plus spread duration on `baa_spread` (coupon and maturity from the CSV or broker); futures as notional on their underlying factor | Fixture tests on hand-priced bonds and a futures position |
| 9 | **Moved to extensions (owner, 2026-12-17: only stocks held; spec/17 §17.1).** Crypto: BTC factor plus equity beta (history from 2014, labelled short), 7-day trading with weekend gaps in the paths; margin on crypto only if the broker allows it (checked) | Fixture tests; weekend days present in crypto paths only |
| 10 | Phase-3c-ii gate: margin tolerance (step 6) met; zero order calls (test from step 2 and a search of the audit log); the §15b brokerage and privacy rules walked through item by item in `reports/phase3c_ii_gate.md` with **no personal figures in it** (pass/fail and error sizes as % of the requirement only; the detail stays in `data/private/`) | Report committed. **Show owner** |

Not in 3c-ii: options, bonds, futures and crypto (steps 7-9, moved to extensions by the owner on 2026-12-17: the owner holds only stocks; a held position of those types is left out and its share of value shown); anything shown to anyone but the owner (legal opinion, §0 decision 4), web pages (phase 5), ETF look-through, other brokers, option chains (§0 decision 13).

### Phase 3d work breakdown
One PR-sized step each (written 2026-12-17, before any 3d code; spec/20, `spec/decisions.md` 2026-12-17). The owner's private use only, like everything before phase 5 (§0 decision 4; §20.10). Every model is fitted and selected on pre-2000 data only (§2 rule 3, §20.4); the frozen fit may be run on today's data to give the owner a live reading (appended to the live log, §2 rule 7), but nothing after 1999 is scored, compared or summarised before phase 4. No output names a strategy, strike, expiry, entry or exit, and the banned words of §20.1 are checked by a test.

| # | Step | Done when |
|---|---|---|
| 1 | Data: VXO from FRED `VXOCLS` (1986-2021; the 1986-1989 implied proxy, flagged); the real start of the S&P 500's open, high and low (the first day they differ from the close) recorded in `reports/data_readiness.md`; a scheduled-event calendar (FOMC from the Federal Reserve, CPI and payrolls from BLS) with `available_at` = the date each year's schedule was published, never back-filled (§20.9). If schedules before 2000 cannot be dated point-in-time from free archives, the event count is "not tested" and `vol_har_iv_x` drops that term (owner's yes needed, asked at this step) | Fixture tests per parser; readiness report regenerated; no-look-ahead property test on the calendar |
| 2 | Realised volatility (`volatility/realised.py`, `config/volatility.yaml`): the target RV over 9, 30 and 93 calendar days on the NYSE calendar (§20.2); range-based daily variance (Parkinson, Garman-Klass) as inputs where real OHLC exist | Hand-computed fixtures (window arithmetic over holidays and month ends; estimators against the papers' formulas); target uses only days after the as-of date and inputs only days on or before it (property test) |
| 3 | The model ladder (`volatility/models.py`): `vol_rw`, `vol_ewma` (λ 0.94), `vol_garch` (GJR-GARCH(1,1), Student t, `arch`), `vol_implied`, `vol_har`, `vol_har_iv`, `vol_har_iv_mood`, `vol_har_iv_x`, fitted to log variance, one fit per horizon, signs fixed before fitting and enforced by bounded least squares (§2 rule 4), parameter limits (§20.3 rule 1) | Coefficients recovered from simulated data with known values; a sign constraint holds when the data push the other way; median and mean forecasts by hand |
| 4 | Forecast and evaluation (`volatility/forecast.py`, `evaluate.py`, `sd vol --as-of`): expanding walk-forward on pre-2000 data (realised-only models from 1928, implied models from 1990 with VXO 1986-1989 flagged); the selection rule of §20.3 rule 3; the 80% range from out-of-sample log errors by tercile; QLIKE, squared error, Diebold-Mariano (HAC), the Model Confidence Set, Mincer-Zarnowitz, encompassing; non-overlapping windows for headline numbers. Test design and the selection written in `spec/decisions.md` before the run | Loss and test functions against hand-computed fixtures and published examples; `sd vol` gives the same numbers in a backtest and live for the same as-of date (§2 rule 6) |
| 5 | **Reduced (owner, 2026-12-18): matching index, forecast with range, difference in points, price sentence; no percentile, words or "gap before" table.** Implied side (`volatility/implied.py`): the matching index per window (VIX9D, VIX, VIX3M; the 30-day VIX before they exist, said so), the gap in volatility points, its expanding percentile and words (§20.6); "when the gap was here before" from pre-2000 windows only until phase 4 (labelled) | Fixture tests; the banned-words test over every volatility output |
| 6 | Level calculator (`volatility/touch.py`): filtered historical simulation on `vol_garch` residuals rescaled to the published forecasts, 20,000 seeded paths, zero drift; the lognormal option-priced version (labelled "ignores skew"); the daily surface (−25% to +25% by 0.5%, each trading day to 93 days) cached after the close by the daily job, with the forecast appended to the live log | Property tests of §20.7 (touch ≥ finish; monotone in level and date; 1 at the last close; driftless touch close to twice finish; no look-ahead; the cached surface equals a fresh computation) |
| 7 | **Done 2026-12-18: not met; owner kept the outlook private and labelled, 93-day range withheld (`spec/decisions.md`).** Phase-3d gate (`reports/volatility_gate.md`, `sd volatility-gate`): on pre-2000 walk-forward, the published model beats `vol_ewma` and `vol_garch` at every horizon (QLIKE, DM p < 0.10); the 80% range passes Kupiec and Christoffersen; the comparison with `vol_implied` reported whatever it shows; by condition and the 20 largest misses; the §10c.8 grade; level-calculator probabilities graded on the fixed grid (§20.5) | Report committed. **Show owner**; a failed gate goes to the kill criteria, never rescued by tuning |

Not in 3d: web pages, alerts, rules and the weekly brief (phase 5); the touch chance on held option positions (§20.8: after the legal opinion, and options are an extension, §17.1); option chains (§0 decision 13).

### Phase 4 work breakdown (written 2026-12-18; **approved by the owner 2026-12-19**; decisions of step 0 in `spec/decisions.md`)
Phase 4 is the one irreversible step: everything is frozen (`git tag frozen-v1`) and the holdout (US 2000-2026 and the 8 held-out markets) is opened once (§2 rule 3). Nothing here runs on holdout data until the owner approves this plan and, separately, the tag.

| # | Step | Done when |
|---|---|---|
| 0 | **Pre-freeze decisions (owner).** (a) Publication lags below the observed ALFRED delay: 80 FRED series have 31,667 periods from 2000 on dated by lag, not by a vintage (about 20% of those periods; mostly daily market series public at the source's close, e.g. `T10Y3M`, `BAA10Y`, `VIXCLS`). Proposed rule: daily market series keep their lag (public at the close); any lower-frequency series with holdout periods dated by lag gets the 90th percentile of its observed delay. Changing a lag changes pre-2000 scores slightly and invalidates the score cache. (b) Sector scorecards v2: five pre-1970 replication p values known wrong (no grade changes); rerun (~38 h) or freeze with the known error stated. (c) Trigger tags in `config/episode_tags.yaml` (judgment, open items in docs/PROGRESS.md). (d) Whether the 3c-ii margin gate must finish first (proposed: no; it is tested on live reads, not the holdout) | Each answer recorded in `spec/decisions.md`; any change built, tested and its reports regenerated before step 1 |
| 1 | **Holdout guard and freeze check** (`backtest/holdout.py`, `sd freeze-check`): one function every holdout computation goes through, which refuses unless HEAD is the `frozen-v1` tag with a clean tree and appends the opening (date, commit, what was opened) to `reports/holdout_log.md`; `sd freeze-check` lists every pre-2000 cut-off in the code (`TRAINING_END` and the like), confirms each score cache matches HEAD, the full suite passes and every gate report was generated at HEAD's code | Tests: the guard refuses on any other commit, a dirty tree or a second opening of the same component; the check fails on a stale cache or report |
| 2 | **Dry run on training data**: the whole holdout pipeline run with the window moved to 1975-1999 (training data only) to measure run time and catch failures before the real opening; reports go to a scratch folder and are not committed | Every component runs end to end; run time per component recorded |
| 3 | **Freeze (owner approves the tag)**: caches rebuilt on `main`, `git tag frozen-v1`, hash and data snapshot in `reports/frozen_v1.md` | Tag pushed; never moved (§15.4) |
| 4 | **Open the holdout once** (`sd holdout-run`, through the guard): market scores and their baselines (US, weekly 2000-2026, same code path); indicator scorecards and grades (§10c.7: holdout Monte Carlo p, A/B now possible); sectors; analogs; volatility forecasts and the level calculator; the portfolio engine on the model portfolios; the outcome tables (§19.2); held-out markets where the score is defined | `reports/holdout_v1.md` and per-component tables committed; `reports/holdout_log.md` shows one opening; failures reported as they are |
| 5 | **Robustness**: the full-history walk-forward (refit each January on all earlier data, §10 protocol 5) beside the holdout result | Reported beside, never blended |
| 6 | **Owner review**: launch path, narrower product, or stop (the phase-4 gate) | Owner's choice in `spec/decisions.md` |
| 7 | **Production refit** (`production-v1`, §10 protocol 6), only after step 6 | Tag and report |

Not in phase 4: web pages (phase 5); anything public.

### Kill criteria (agreed in advance)
If at the phase-1 or phase-2 gate the composite does not beat both the base rate and the volatility-only estimate on pre-2000 walk-forward, do not add indicators or tune to rescue it. Report, and the owner chooses between:
1. **Narrower product:** the volatility-only estimate, the analog engine, sector Relative Risk and Portfolio Risk, which are useful without a predictive composite.
2. **Percentile display:** show how unusual conditions are, without claiming a probability.
3. **Stop.**

---

## 15. Engineering standards

These are part of "done". A step that works but breaks one of them is not finished.

### 15.1 Environment and commands
- Python 3.12 (3.11 minimum), managed with `uv`; `uv.lock` is committed. Nothing is installed globally.
- One command each, also wired into `make` and CI: `uv sync` (install), `uv run pytest` (tests), `uv run ruff check .` and `uv run ruff format --check .` (lint, format), `uv run mypy src` (types), `uv run sd <command>` (the project CLI: `ingest`, `score --as-of`, `vol --as-of`, `backtest`, `report`, `serve`).
- `pre-commit` runs ruff, format, mypy and the secret scan before every commit.
- Configuration comes from environment variables read through one `pydantic-settings` class; `.env.example` lists every variable with a comment and no real values. YAML config is validated by pydantic models on load: a bad file stops the run with the file, field and reason.

### 15.2 Code
- **Style.** ruff with rule sets E, F, I, B, UP, SIM, PT, S (security), RUF; line length 100; ruff format. mypy in strict mode, no `Any` in public signatures, `# type: ignore` only with the error code and a reason.
- **Shape.** Small pure functions for anything numerical: data in, data out, no hidden state. No module-level mutable state, no wildcard imports, no mutable default arguments. One responsibility per module, following the layout in §4.
- **Time.** Never call `datetime.now()`, `date.today()` or `time.time()` in engine code: take the as-of date or an injected clock. All dates and calendars go through the conventions module (§5). Timestamps are timezone-aware.
- **Data access.** Engine code reads observations only through `asof()` (§5). SQL is always parameterised; never build a query by joining strings.
- **pandas and numbers.** Explicit dtypes; no chained assignment; never `inplace=True`; index by date explicitly. float64 throughout; compare with a tolerance, never `==`. Missing values follow the staleness rules (§5): never fill silently, never let a NaN reach a score.
- **Randomness.** A seeded `numpy.random.Generator` is passed in as an argument. No global seed, no unseeded draws.
- **Errors.** One exception hierarchy (`SecondDerivativeError` → `DataError`, `ConfigError`, `LicenceError`, `ValidationError`). Fail loudly on bad data. No bare `except`, no swallowed exceptions; catch only what you can handle, and log the rest with context.
- **Logging.** `structlog`, JSON, one event per line with the run id, as-of date and code hash. No `print`. Never log secrets, tokens, emails, positions, rule text or licensed raw values.
- **Names and units.** Names say the unit where it could be confused: `spread_pct_points`, `lead_weeks`, `prob` (0–1) against `score` (0–100). Ids match `research/indicator_registry.csv`.
- **Docstrings.** Every public function: one line on what it returns, the units, and what "as of" means for it. Comments explain why, not what.

### 15.3 Tests
- pytest. No network in tests: ingestion is tested against recorded responses. Tests are deterministic (fixed seeds) and independent of order and of today's date.
- **Required property tests** (hypothesis): (1) no look-ahead: for random dates t1 < t2, scores as of t1 are identical whether or not data after t1 exists; (2) Bear Risk ≤ Correction Risk on every date; (3) category contributions sum to the change in the score; (4) coverage and staleness rules; (5) the time machine equals the cached as-of outputs (§19.1); (6) the level calculator: the chance of touching a level is never below the chance of finishing beyond it, falls as the level moves away and rises with the date (§20.7).
- **Required unit tests.** One fixture test per transform; every metric and bootstrap against a hand-computed fixture; every indicator's YAML validates; positive controls pass and negative controls fail (§10c).
- **Required web tests** (phase 5): each template renders with the fixture store; an automated accessibility check (axe) on every page; Playwright smoke tests for sign-up, sign-in, cancel, delete account, the time machine and a rule trigger; authorisation tests proving one member can never read another's data.
- **Coverage.** At least 90% of lines in `store`, `indicators`, `scores`, `validation`, `volatility`; at least 80% overall. Coverage is a floor, not the goal.
- Test data is synthetic or public and small. Never commit licensed raw data, real portfolio data or real email addresses.

### 15.4 Git, review and CI
- One branch and one pull request per step in the work breakdown (§13); nothing goes straight to `main`. Conventional commit messages (`feat:`, `fix:`, `test:`, `docs:`, `chore:`).
- Every pull request says: what and why, the spec section it implements, how it was tested, and any §0 decision it touches. Update `CHANGELOG.md` for anything a reader of the site could notice.
- CI on every pull request: ruff, format, mypy, pytest with coverage, `pip-audit`, a secret scan (gitleaks), and a licence check on dependencies. A red check is never merged. While GitHub cannot run the checks (account billing, since 2026-12-08; owner), a pull request may be merged on a local run of the same checks on its head commit (`ruff check`, `ruff format --check`, `mypy src`, full `pytest`, all passing), stated in the pull request; a check that ran and failed still blocks. Actions are pinned by commit hash and run with the least permissions that work.
- Tags `frozen-v1`, `production-v1` and their successors are never moved or deleted (§2 rule 3). Never rewrite history on `main`.

### 15.5 Dependencies
- Prefer the libraries named in §4. A new dependency needs one line of reason in the pull request.
- Licences: MIT, BSD, Apache-2.0, ISC, PSF, MPL-2.0 and NCSA (a BSD-style licence; `arch` uses it) are fine. Anything GPL, AGPL or "non-commercial" needs the owner's yes first.
- Versions are pinned through `uv.lock`; one update pull request a week; `pip-audit` findings are fixed or documented within 7 days.

### 15.6 Data and reproducibility
- Raw downloads are stored unchanged with a checksum and the download time; ingestion is idempotent (running it twice changes nothing).
- Reports are generated files in `reports/` carrying the git hash, the data snapshot date and the library versions. A report is never edited by hand.
- Schema changes are numbered migration files, applied in order and never edited after merging.
- Derived tables are cached by as-of date and code version; a code change invalidates the cache, never silently reuses it.
- Nightly encrypted backup of the store and the live log; a restore is tested every quarter and the result noted in `reports/`.

### 15.7 Performance
- The daily job (ingest, indicators, scores, analogs) finishes within 15 minutes on the owner's machine.
- Pages are served from cached outputs: 300 ms at the 95th percentile on the server; under 300 KB per page without fonts. Charts are server-rendered SVG. No client-side framework; htmx only where a page needs partial updates.

### 15.8 Definition of done
A step is done when: the "done when" line in §13 is met; tests exist and CI is green; the standards in §15–§15c hold; no secret, personal data or licensed raw value is in the repo or the logs; the affected spec section is still true (or was updated, with an entry in `spec/decisions.md`); and the owner has been shown what was built, including what failed.

---

## 15b. Security and privacy standards

The site will hold email addresses, payment relationships, members' own rules and, later, brokerage positions. Treat every one of those as something that must not leak. These rules apply from the first line of web code; "single user for now" is not a reason to skip any of them.

### Secrets
- Secrets live only in environment variables or the hosting platform's secret store. Never in the repo, in config files, in logs, in error messages or in test fixtures. `.env` is gitignored; the secret scan runs in pre-commit and CI.
- Each secret has one purpose and the least access that works. Rotate on any suspicion and at least yearly. A leaked secret is rotated first and investigated second.

### Accounts and sessions
- Passwords: at least 12 characters, hashed with argon2id, never stored or logged in any other form, never emailed. Sign-in links are single-use and expire in 15 minutes.
- Sessions are server-side, in a cookie that is `HttpOnly`, `Secure`, `SameSite=Lax`; the id is rotated at sign-in and destroyed at sign-out; 30 days idle, 12 hours for anything under Account.
- Sign-in, sign-up, reset and sign-in-link requests are rate-limited per address and per account, and answer the same way whether or not the account exists.
- Two-step sign-in (an authenticator app) is offered to everyone and required before a brokerage account can be connected.
- Changing the email, the password, the plan or the broker connection, and deleting the account, all ask for the password again and send a notice to the old address.

### Authorisation
- Deny by default. Every request for personal data checks that the row belongs to the signed-in member, in one shared function, not page by page. Tests prove a member cannot read or change another member's rules, alerts, positions or invoices by changing an id.
- There is one plan. Access checks (signed out; signed in on trial or subscribed; ended) are made on the server for every protected response. Hiding something in the page is not a control.
- No shared or default admin accounts. Admin actions are the owner's, behind two-step sign-in, and every one is written to the audit log.

### Web
- Jinja autoescaping stays on. Never mark user content as safe. Member-written text (rule actions, notes) is always escaped and never interpreted as HTML or as a template.
- Every state-changing request carries a CSRF token and uses POST. GET never changes anything.
- Headers on every response: a Content-Security-Policy that allows scripts and styles only from our own origin (so production uses a stylesheet and no inline scripts; the designs use inline styles only for portability), `Strict-Transport-Security`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: strict-origin-when-cross-origin`, and `frame-ancestors 'none'`.
- All input is validated by pydantic models at the edge: types, ranges, lengths. Reject, do not repair.
- File uploads (positions as CSV): 1 MB limit, parsed as text with a strict schema, never executed, never stored in a web-served folder. CSV downloads prefix any cell starting with `=`, `+`, `-` or `@` so a spreadsheet cannot run it.
- The server never fetches an address supplied by a user.
- Error pages show a reference number, never a stack trace or a query.

### Payments
- Card details never touch our servers: use the payment provider's hosted checkout and customer portal (§0 decision 9). We store only the provider's customer id, the plan and its status.
- Webhooks are verified by signature, handled idempotently and logged without card data. Plan status comes from the provider, not from the browser.

### Brokerage and portfolio data (§9c)
- Read-only access only. The client code has no order, transfer or instruction method at all, and a test proves it (§2 rule 11).
- Tokens are encrypted with a key held outside the database, never logged, and revoked at the provider when the member disconnects.
- Positions, balances, rule text and notes are encrypted at the field level as well as on disk. Store the minimum: no full account numbers, no names, no addresses.
- Every call to a broker is written to an append-only audit log: who, when, which endpoint, result.

### Personal data and privacy
- Keep an inventory (`docs/data-inventory.md`): each item of personal data, why it is held, where, for how long, who can read it. Nothing is collected that is not on that list.
- "Download my data" and "delete my account" work without contacting anyone (§12). Deletion removes the data within 30 days, including from backups as they roll over; invoices are kept as tax law requires and nothing else.
- No advertising or third-party tracking scripts. Usage measurement is self-hosted and cookieless, with no personal data. The only cookie is the session.
- Personal data never leaves production: no copies on a laptop, in a notebook, in a test fixture or in an issue.
- Email: SPF, DKIM and DMARC are set up before the first send; every commercial email has the sender's name, a postal address and a one-click unsubscribe; consent and its wording are recorded (§14).
- Transport is TLS 1.2 or newer everywhere, including between our own services.

### Logs, monitoring and incidents
- Application logs hold no personal data and are kept 90 days. The audit log (sign-ins, admin actions, broker calls, plan changes, data exports, deletions) is append-only and kept at least a year.
- Alert the owner on: repeated failed sign-ins, any authorisation failure on personal data, a webhook signature failure, a secret-scan hit, a failed backup.
- If personal data may have been exposed: stop the leak, tell the owner at once, write down what is known and when, and prepare the notices the law requires (§14). `SECURITY.md` and `/.well-known/security.txt` say how to report a problem.

### Before real users
- Before any second user: the checks above, a privacy notice, and a written walk-through of the OWASP Top 10 against the app, kept in `reports/`.
- Before billing is switched on: a review by an outside tester (§0 decision 12) and a restore test.

---

## 15c. Web, accessibility and API standards

- **Accessibility.** WCAG 2.2 level AA. Semantic HTML first (headings in order, real buttons and links, labelled form fields, tables with header cells); everything works by keyboard with a visible focus ring; text contrast at least 4.5:1; nothing depends on colour alone (signs, words or shapes carry the meaning as well); respect `prefers-reduced-motion`. Every chart has a text summary and a link to its numbers as a table.
- **Colour-blind readers and light use.** The coral and aqua pair is checked in simulated red-green colour blindness at the phase-5 gate; if two states cannot be told apart without colour, fix the design. A light theme is required for the Weekly brief and How it works (reading in daylight and printing) and follows `prefers-color-scheme` elsewhere once its tokens are approved by the owner.
- **Browsers and sizes.** The last two versions of Chrome, Safari, Firefox and Edge; iOS Safari 16 and later. Layouts from 360 px to 1920 px with no sideways scrolling of the page (§12 phone rules).
- **Words and numbers.** English, sentence case, the wording rules of §12. Times are Eastern and say so. Numbers use the formats in §12 (64.0; +1.75 /wk; 2026-11-06 in logs).
- **Public pages** (home, how it works, evidence, weekly brief, past declines, pricing): a unique title and description, one canonical address, a sitemap entry, structured data where it fits. Account pages are marked `noindex`.
- **API.** FastAPI under `/api/v1`. Every read takes `as_of` and goes through the same engine as the pages. Requests and responses are pydantic models; errors are `application/problem+json` with a stable `type`; lists are paginated; responses carry an `ETag`; requests are rate-limited. The OpenAPI document is generated and checked into `docs/`. Licensed raw values are never returned (§14).
- **Email.** Table-based HTML with a plain-text part, tested in the major mail clients, charts as images with alt text.

---

## 15d. Operations and live monitoring
- **v1 is single-user (the owner).** Owner's machine or one small VM; scheduled jobs in GitHub Actions; DuckDB + Parquet with a nightly copy to object storage; secrets only in environment variables or Actions secrets. Before any second user: everything under "Before real users" in §15b.
- Every job writes a run record (start, end, rows, source status, code hash). Failures email the owner.
- **Monitoring from launch**, reported monthly: (1) data drift: population stability index of each indicator's last 52 weeks against its training distribution, flagged above 0.25; (2) calibration drift: running live Brier and log loss against the range the backtest implies (CUSUM alarm); (3) jump check: a day-to-day score move above 8 points is held for a data-error check before it is published; (4) revision check: recompute the last 52 weeks with the latest vintages and report the gap to the as-published values; (5) baseline check: live score against the volatility-only estimate.
- **Post-decline review** within 14 days of every 10% S&P 500 decline, and of every expired warning (§19.8).
- Model changes only at the January refit (§10 protocol 7); every change goes in the public changelog (§12 screen 12).
