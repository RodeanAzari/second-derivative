# What is forecastable, and what a person can do with it

2026-12-22. Labels: **[P]** read in the paper; **[S]** abstract, summary or search extract only; **[M]** measured here; **[R]** your `reports/`. "Not found" means I found no number, not that none exists.

## Answer

- **Size of moves is forecastable; direction barely is.** Volatility, worst fall over 1-6 months, beta and portfolio loss ranges are the strong targets.
- **Twelve months is the wrong horizon for "-10%".** [M] The chance of a 10% fall within 21 trading days was 1% from calm markets and 6% from volatile ones. Within 252 days it was 59% and 56%: no separation.
- **Once a dip starts, plain historical odds are the honest tool.**
- **Most products checked publish readings, not scored forecasts.** A score sheet would stand out.

**[M] method:** S&P 500 closes to 1999 only (no holdout data), one run, no tuning, no significance tests. Worst fall is peak-to-trough inside the window. Forecasts are expanding-window regressions tested from 1950 on non-overlapping windows; volatility groups are full-sample terciles. Pre-register before use.

## Evidence and features

X marks a number the product would fill in.

| Quantity, horizon | Out-of-sample skill | Free data | Feature and sentence |
|---|---|---|---|
| Volatility, 20 days, 50+ assets | R² 49-51% pooled, against 28% for last month's volatility [P1]. Intraday inputs; daily data scores lower. [R] No model beat option prices before 2000 | Yahoo, Cboe | Weather strip: "Expect daily moves near X%, rougher than X% of history." |
| Worst fall given volatility and trend | [M] R² on log worst fall: 23%, 12%, 11%, 16% at 21, 63, 126, 252 days (598, 198, 99, 49 windows). Trend added almost nothing | Yahoo | Fall range: "From conditions like these, the typical worst fall in 3 months was X%." |
| Dip becomes correction | [M] 1950-99: 17 of 47 dips of 5% reached 10%; 8 reached 20%. To 2025: 24 and 11 of 66 [S2]. A driftless random walk gives 49% and 23%. Volatility at the dip did not help (10/24 calm, 7/23 volatile) | Yahoo | Dip tracker: "About 1 in 3 dips like this reached 10%; about 1 in 6 reached 20%." |
| Depth and recovery | [M] Median trading days from the -5% close to a new high: 32 (stopped above -10%), 120 (-10 to -20%), 501 (-20% or worse). Descriptive | Yahoo | Recovery clock: "Falls this deep took a median of X months to recover." |
| Portfolio loss range | [R] US equity's 90th-percentile fall was exceeded 12.3% of the time at 1 month and 16.2% at 1 year; target 10% | Yahoo | Loss budget: "A 1-in-10 month would cost about $X." |
| Stock-bond correlation, 5 years | Forecast-outcome correlation 0.63, against 0.23 for extrapolation [S3]. One team; it projected a strongly negative correlation in mid-2020, before both fell in 2022 | FRED, Yahoo | Cushion check: "Bonds have moved with stocks lately; they may not cushion a fall." |
| Correlation between stocks | Beats standard models [S4]; number not found | Yahoo | "Your X holdings behave like X independent ones." |
| Beta, sector risk | Exponentially weighted daily beta with shrinkage predicts best [S5]; R² not found | Yahoo, Ken French | "This holding usually moves X% when the market moves 1%." |
| Sector crash after a run-up | A 100% two-year run-up raised the odds of a 40% crash from about 20% to 53%; similar abroad [S6]. Few cases | Ken French | Heat flag: "Sectors that ran this far crashed about half the time." |
| Momentum crashes | Dynamic version about doubles the Sharpe ratio [S7] (authors' claim) | Ken French | "Rebounds after crashes have hurt recent winners most." |
| FOMC, CPI, jobs days | Excess return 11.4bp against 1.1bp on other days, with similar volatility, 1958-2009 [S8]. S&P moves were about as large as priced [S9] | Fed, BLS calendars | Event ruler: "Options price a X% move; similar days moved X%." |
| Overnight and intraday | No market-level skill number found; stock effects differ by session [S10] | SPY open and close | "X% of your recent risk came while markets were closed." |
| Liquidity | Illiquidity is persistent and predictable [S11]; number not found | Yahoo price and volume | "Trading conditions are thinner than on X% of days." |
| Volatility regimes | Persistent; regime strategies beat static ones in authors' tests [S12] | Yahoo | "Rough spells have lasted a median of X weeks." |
| Earnings revisions | A bias, not a signal: quarterly estimates fall 3.1% on average within the quarter (10 years) [S13] | FactSet posts; history is paid | "Cuts are X%; the usual cut is 3.1%." |
| Recession | RMSE, forecasters against yield curve: this quarter 0.261 against 0.313; four quarters out 0.342 against 0.311 [P14]. The curve stayed above 50% for 21 of 22 months to September 2024 with no recession [S15] | FRED, Philadelphia Fed | Two dials: "Now: X%. A year out: X%, from a signal that recently misfired." |
| Fed path | Error 9bp at 1 month, 24bp at 3, 57bp at 6; real-time model 17, 42, 77 [P16]. 1994-2004; the futures fit is in-sample | Futures quotes | "Markets expect X%; six-month misses have often exceeded half a point." |
| Credit spreads | About 10% lower error for activity four quarters ahead [S17]; no equity-timing claim | FRED, Fed EBP | "Credit stress points to a weaker economy, not a crash date." |
| Growth-at-risk | Financial variables add little beyond real data [P18]; GARCH is more accurate than quantile regression [S19] | FRED, NY Fed | Context only |
| Returns, 1-12 months (SVIX) | R² 0.42%, 1.49%, 4.86%, 4.73% at 1, 3, 6, 12 months, 1996-2012 [P20] | VIX as rough proxy; SVIX needs option chains | "Investors are being paid more than usual to hold stocks." |
| Returns, 10 years | Sources conflict. Vanguard, since 1985: error 7.8 points for CAPE, 6.2 for the historical average, 4.1 for its own model [S21]. Another paper: R² 46.7% for CAPE [S22]. Few independent decades | Shiller, FRED | Decade fan: "Plan on X% a year, but X% to X% is plausible." |
| Seasonality | About 10 points between half-years in 37 markets [S23]; a later bootstrap study finds it weakened or vanished [S24] | Yahoo | Do not build |

## Drawdown control: for and against

- **Volatility targeting, for:** US equity Sharpe rose from 0.40 to 0.48-0.51 and tails shrank, 1927-2017 [P25].
- **Against:** in real time, only 45 of 103 volatility-managed combinations beat the original on Sharpe, and 31 on investor utility [P26].
- **Trend following, for:** positive in 8 of the 10 worst 60/40 drawdowns since 1880, with its own drawdowns up to 25% [P27].
- **Against:** across 155 years of moving-average rules, no significant outperformance in the second half [S28].
- **Use:** present both as smoother rides at a cost.

## How others present risk

| Product | Presentation | Track record found |
|---|---|---|
| [NY Fed Outlook-at-Risk](https://newyorkfed.org/research/policy/outlook-at-risk) | Monthly ranges for growth, jobs, inflation | Research tests; no live scoring found |
| [OFR stress index](https://www.financialresearch.gov/working-papers/files/OFRwp-17-04_The-OFR-Financial-Stress-Index.pdf) | Current stress | In-sample tests |
| [Philadelphia Fed anxious index](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/anxious-index) | GDP-decline odds; 17.4% for Q1 2027 | Data file; no score on the page |
| [Goldman bear indicator](https://www.cnbc.com/2018/11/12/goldmans-bear-market-indicator-shows-zero-returns-over-next-year.html) | Composite; above 60% means caution | None found; press claims only |
| [Hedgeye](https://insights.hedgeye.com/risk-manager) | Regimes and price ranges | None found; says "back-tested" |
| CrossBorder Capital | Liquidity indices | None found |
| MacroMicro | Not checked: site blocked access | Unknown |

## Ten ideas, ranked

Evidence x usefulness, each out of 5, my judgement.

1. **Loss budget (25).** The user sets a tolerable dollar loss; the page shows how often current holdings would breach it. Widen the known-too-narrow tails first.
2. **Dip tracker (20).** Opens at -5%: live odds of -10% and -20%, recovery times, and the random-walk odds beside them.
3. **Public forecast score sheet (20).** Every forecast is logged, scored and compared with a naive rule. "Our 1-in-10 falls happened X in 10 times."
4. **Risk weather (20).** One-month fall ranges for stocks, bonds, gold, oil and currencies, pooled across assets.
5. **True diversification meter (16).** Effective number of independent holdings, now and in past stress.
6. **Policy simulator (16).** Hold, volatility-target or trend rule on the user's own mix, with costs and missed gains.
7. **Horizon ladder (15).** Replaces the single 12-month score: 1-3 months from volatility, 12 months from recession, 10 years from valuation. Each shows its tested skill.
8. **Sector heat and crash odds (12).** Run-up, volatility and issuance, with the case count.
9. **Event ruler (12).** The priced move beside comparable past days, in dollars for this portfolio.
10. **Decade planner (12).** A wide 10-year range with the disagreement between methods shown.

**Start with 2 and 4:** free data, many observations, and testable before 2000. Changing score targets needs the owner's approval, and "tell me when to act" wording conflicts with the no-signals rule.

## Sources

1 [Risk Everywhere](https://research-api.cbs.dk/ws/portalfiles/portal/57308061/lasse_heje_pedersen_et_al_risk_everywhere_publishersversion.pdf), Table 5 ·
2 [Betashares](https://www.betashares.com.au/advisers/insights/history-of-market-corrections/) ·
3 [State Street](https://www.statestreet.com/web/insights/articles/documents/Stock-bond-correlation-full-paper.pdf) ·
4 [Bollerslev, Li, Tang](https://afajof.org/management/viewp.php?n=28840) ·
5 [Hollstein et al.](https://econpapers.repec.org/RePEc:eee:finmar:v:44:y:2019:i:c:p:91-118) ·
6 [Bubbles for Fama](https://www.nber.org/system/files/working_papers/w23191/w23191.pdf) ·
7 [Momentum Crashes](https://business.columbia.edu/sites/default/files-efs/pubfiles/4607/mom11.pdf) (abstract) ·
8 [Savor, Wilson](https://ideas.repec.org/a/cup/jfinqa/v48y2013i02p343-375_00.html) ·
9 [ORATS](https://www.interactivebrokers.com/campus/ibkr-quant-news/sp-500-options-fed-cpi-and-jobs-days-moved-about-as-much-as-priced/) ·
10 [Tug of War](https://personal.lse.ac.uk/polk/research/TugOfWar.pdf) ·
11 [Realized Illiquidity](https://pubsonline.informs.org/doi/10.1287/mnsc.2023.02505) ·
12 [Regime Shifts](https://rpc.cfainstitute.org/research/financial-analysts-journal/2012/regime-shifts-implications-for-dynamic-strategies-corrected) ·
13 [FactSet](https://insight.factset.com/analysts-making-larger-cuts-than-average-to-eps-estimates-for-sp-500-companies-for-q4) ·
14 [Rudebusch, Williams](https://www.frbsf.org/wp-content/uploads/wp07-16bk.pdf), Table 1 ·
15 [Hackernoon](https://hackernoon.com/the-recession-that-never-came-rethinking-the-inverted-yield-curve) (weak); [BMO](https://economics.bmo.com/publications/detail/9f5fe6ee-3de5-42b5-bf27-f67d7f591ebe/) agrees it misfired ·
16 [Gürkaynak, Sack, Swanson](https://www.frbsf.org/wp-content/uploads/wp06-04bk.pdf), Table 2 ·
17 [Faust et al.](https://www.federalreserve.gov/pubs/feds/2012/201277/index.html) ·
18 [When Is Growth at Risk?](https://brookings.edu/wp-content/uploads/2020/12/Plagborg-Moller-FINAL-WEB.pdf) ·
19 [Brownlees, Souza](https://bse.eu/research/publications/backtesting-global-growth-risk) ·
20 [Martin](https://www.fmg.ac.uk/sites/default/files/publications/DP750.pdf), Table 2 ·
21 [Vanguard interview](https://alphaarchitect.com/2018/08/03/a-qa-discussion-with-vanguard-researchers-on-the-fair-value-cape-ratio/) ·
22 [Component CAPE](https://alphaarchitect.com/cape-ratios/) ·
23 [Andrade et al.](https://econpapers.repec.org/RePEc:taf:ufajxx:v:69:y:2013:i:4:p:94-105) ·
24 [Dichtl, Drobetz](https://econpapers.repec.org/RePEc:eee:finana:v:38:y:2015:i:c:p:29-43) ·
25 [Harvey et al.](https://people.duke.edu/~charvey/Research/Published_Papers/P135_The_impact_of.pdf) ·
26 [Cederburg et al.](https://www.lehigh.edu/~xuy219/research/COWY.pdf) ·
27 [Hurst et al.](https://fairmodel.econ.yale.edu/ec439/hurst.pdf) ·
28 [Zakamulin](https://papers.ssrn.com/abstract=2677212)
