# Cross-section and other markets: what can they add?

Evidence tags: **[R]** source text read; **[S]** search summary or abstract only; **[M]** memory, verify; **[local]** `reports/scorecards_v2.csv` or `graveyard_v1.md`. Odds are my judgement of a measurable gain over a HAR-type volatility baseline, not measurements. No tests were run.

## Main findings

1. **Expect small gains.** Paye tested macro and credit predictors of volatility: none significantly beat the baseline alone, the all-in model did poorly, but **equal-weighted averages of single-predictor forecasts often won**, by small margins and less so without the 1970s [[R](https://vtechworks.lib.vt.edu/bitstream/10919/78015/1/Dejavol_prepub.pdf)]. Average forecasts, not features.
2. **Credit and funding are the most consistent outside predictors** across asset classes, but equity volatility gains little [[S](https://www.bis.org/publ/work374.htm)].
3. **Several standard forms already failed here** [local, AUC]: absorption 0.47, industry drawdown breadth 0.49, dispersion 0.57, run-up 0.59, run-up acceleration 0.62 (all Correction); average correlation 0.37 (Bottoming, wrong side of 0.5). Do not retry them alone. Stock-bond gap (`mood_safe_haven`) scored 0.76 for Bottoming, on 10 events.
4. **The industry crash question has better evidence than the index one,** and more events.

## Known signals, ranked by usefulness here

"Have" = pre-2000 inputs in the store.

| Signal | Formula | Data | Evidence | Horizon | Odds |
|---|---|---|---|---|---|
| Industry run-up crash | 2y return ≥100% raw and net of market; crash = 40% drawdown within 2y | Have, 1926 | Crash odds 20% to 53% as net run-up goes 50% to 100%; similar abroad [[S](https://econpapers.repec.org/RePEc:eee:jfinec:v:131:y:2019:i:1:p:20-43)]. Draft: only 41 US cases, 22 crashed [[R](https://research.njit.edu/leir/sites/research.leir/files/2016_Bubbles_Fama.pdf)] | 1–2y | Sector crash: good. Index volatility: low |
| Credit spreads | Baa−Aaa; Baa−10y; changes | Have, 1919 | See findings 1–2 | 1–3m | 25% |
| Credit-equity divergence | Spread change while index near high | Have | No direct test found | 3–12m | 15% |
| Cross-sectional tail (Kelly-Jiang) | Mean ln(R/u) for pooled daily returns below u, the month's 5th percentile [M] | Needs stocks; 49 industries give about 54 tail points a month | Claimed 4.5% out-of-sample return R² [[S](https://www.nber.org/papers/w19375)]; still among the better predictors later, but subsumed by common idiosyncratic volatility [[S](https://jfqa.org/wp-content/uploads/2025/01/25046_Idiosyncratic-Volatility.pdf)] | 1m+ (returns) | 15% |
| Defensive vs cyclical | Utilities minus market, 4 weeks | Have, 1926 | Volatility 18.0% vs 13.6% when utilities lead, 1963–2013, but **26.1% vs 31.0% in 1926–35** [[R](https://operators.macro-ops.com/wp-content/uploads/2016/03/AnIntermarketApproachtoBetaRotationthe2014DowAwardWinner.pdf)]. No volatility control | 1–4w | 20% |
| Flight to safety | Big bond gain, big stock loss, negative correlation, high volatility | Have (daily Treasuries, 1962 [M]) | Coincides with VIX and TED rises [[R](https://www.federalreserve.gov/pubs/feds/2014/201446/201446pap.pdf)]. Causality also runs from implied volatility to correlation [[S](https://www.cambridge.org/core/journals/journal-of-financial-and-quantitative-analysis/article/stock-market-uncertainty-and-the-stockbond-return-relation/5AE775460C3CAF695D85D5DD5923FC49)] | Days–1m | 20% |
| Momentum crash | 24m market return <0, times 126-day variance | Have, 1927 | Forecasts momentum losses [[R](https://business.columbia.edu/sites/default/files-efs/pubfiles/4607/mom11.pdf)], in market rebounds [[S](https://www.nber.org/papers/w20439)] | 1m | Volatility 5%; Rebound 20% |
| Dispersion; idiosyncratic volatility | Cross-sectional SD; residual SD | Have | Dispersion linked to later volatility [[S](https://eprints.soton.ac.uk/381012/1/Stock_20Market_20Dispersion.pdf)]. Return prediction by idiosyncratic volatility failed when the sample was extended [[S](https://fraser.stlouisfed.org//docs/publications/frbsl_wp/2003-028.pdf)] | 1m | 20% |
| Spillover network | Off-diagonal share of VAR forecast-error variance | Have | Return forecasts worked in-sample only [[R](https://www.efmaefm.org/0EFMAMEETINGS/EFMA%20ANNUAL%20MEETINGS/2024-Lisbon/papers/PedioOption-ImpliedNetworkMeasuresofContagion.pdf)]. A 2026 preprint on 49 industries finds only 1.3–2.9% of log-volatility error is group information [[R](https://arxiv.org/pdf/2611.10367)] | Days–1m | 10% |
| Absorption ratio | Variance share of top N/5 eigenvectors; 15-day minus 1-year mean, in SDs | Have | Authors' in-sample claims; no independent replication found. Neural variant helped at 5-minute and 1-hour horizons [[R](https://arxiv.org/pdf/2002.02008v2.pdf)] | – | 5% |
| Lead-lag industries | Market on lagged industry return | Have | 14 of 34 originally; 1–7 of 48 in the re-test, weaker after data revisions [[S](https://ideas.repec.org/a/eee/empfin/v34y2015icp195-203.html)] | 1m | 3% |
| Low-beta, quality leadership | Low- minus high-beta, levered to beta 1 | Build from industries | Funding-tightness link disputed as an estimation artefact [[S](https://mysimon.rochester.edu/novy-marx/research/BABAB.pdf)] | 1–12m | 10% |
| Intermediary capital | Dealer equity/(equity+debt) | 1970 | Predicts 1y returns in 5 of 7 asset classes at 10%, in-sample [[R](https://bfi.uchicago.edu/wp-content/uploads/jfepublishedversion.pdf)] | 1y | 10% |
| Variance premium | Implied minus realised variance | 1986/1990 [M]; too few events [local] | Holds in several countries [[S](https://www.cambridge.org/core/journals/journal-of-financial-and-quantitative-analysis/article/stock-return-predictability-and-variance-risk-premia-statistical-inference-and-international-evidence/0BE5DE1D942A0342DDBA24D7BFBEA5C8)]. Predicts returns; the variance part predicts instability better [[S](https://nber.org/papers/w18995)] | 1–4m | 10% beyond implied |
| VIX term structure | VIX/VIX3M | None pre-2000 [local] | 5.2% R² for next-quarter returns; working paper [[S](https://www.bauer.uh.edu/departments/finance/documents/seminars/Johnson_020712.pdf)] | 1–3m | 25%, live only |
| SKEW | Option-implied skewness | 1990 [M] | Mixed; its put side did better [[S](https://researchonline.lse.ac.uk/id/eprint/108198)] | to 1y | 5% |
| Short interest | Detrended log mean short interest | 1973; not in store | 13% annual out-of-sample R² [[S](https://econpapers.repec.org/RePEc:eee:jfinec:v:121:y:2016:i:1:p:46-65)]; later work disputes its rank [[S](https://thesis.eur.nl/pub/73709/Thesis_Final_Draft.pdf)] | 3–12m | 10% |
| CFTC positions | Net long / open interest | Short pre-2000 history | S&P: R² 0.02, unstable [[S](https://www.cxoadvisory.com/sentiment-indicators/cot-data-predictive-for-sp500-index/)] | 1–4w | 3% |
| Bond ETF discount | Price/NAV − 1 | 2002+ [M] | ETF prices led NAVs in March 2020 [[S](https://www.bis.org/publ/bisbull06.htm)] | Days | 10%, live only |
| FX carry | High- minus low-yield currencies | Not in store | Commodity moves and currency volatility predict carry [[S](https://econpapers.repec.org/RePEc:eee:jfinec:v:110:y:2013:i:1:p:139-163)]; reverse link not found | 1m+ | 5% |
| Commodity curves, open interest | Basis; open-interest growth | Not in store | Equity evidence the weakest [[S](https://www.nber.org/papers/w16712)] | 1m+ | 3% |
| Breadth thrust | 10-day advance share, below 40% to above 61.5% [M] | Long history paid | 10 great, 3 so-so, 12 horrible since 1928 [[S](https://stockcharts.com/articles/tac/2015/10/tom-mcclellan-zweig-breadth-thrust-signal.html)] | 3–12m | Volatility 0%; Rebound 10% |
| 90% down-volume days | Down volume and points ≥90% | Paid | Vendor claims only [[S](https://www.scribd.com/document/369653221/2002DowAward-pdf)] | Weeks | 10% (Bottoming) |
| High-low range | [ln(H/L)]²/(4 ln 2) | Have; check early quality | Helped some indices, less the S&P 500 [[S](https://www.stir.ac.uk/research/hub/file/1902566)] | 1–22d | 40%; put it in the baseline |

**Replication record:** of 29 newer return predictors, over a third lost in-sample significance and half of the rest did poorly out-of-sample [[S](https://econpapers.repec.org/RePEc:oup:rfinst:v:37:y:2024:i:11:p:3490-3557.)]. I could not get the per-variable table.

## Original combinations, ranked

Fixed forms; `pct` = expanding percentile, `RV` = realised variance. Checked against registry names only, not the 360-candidate basket. All untested.

1. **Hidden volatility gap.** ln[ρ̄₅ᵧ × (Σ wᵢσᵢ,₂₂)² / RV₂₂], where ρ̄₅ᵧ is the 5-year median industry correlation. *Reason:* offsetting industries can make an index look calm; if correlation normalises, its volatility rises without new shocks. Target: 22- and 63-day RV. 1926. **25%.**
2. **Broken run-up, by size.** Σ market shareᵢ × [run-up ≥100% within 24 months] × drawdownᵢ, counted from −15%. *Reason:* the break, not the boom, destroys collateral and wealth. In the draft, the market's two-year excess return averaged −31% when the industry crashed. Target: Correction, 6–24 months. 1928. **20%.** Nearest: `concentration_x_break`.
3. **Froth quality inside run-ups.** Among industries up ≥50% net: mean cross-sectional rank of volatility, acceleration, firm-count growth and net issuance. *Reason:* supply answers overpricing. Target: 40% industry crash. 1928; demean for exchange-coverage jumps. **40%** for sector crash.
4. **Quiet defence.** pct(defensive minus cyclical return over 63 days, after 252-day betas) × (1 − pct RV₂₂). *Reason:* investors who must stay invested cut risk by rotating first. Beta adjustment removes the mechanical effect; a basket avoids relying on utilities. Target: 22–63-day RV. 1927. **20%.**
5. **Failed hedge.** Mean 10-year Treasury return on the S&P's five worst days of the last 63, sign reversed, × pct(bond RV). *Reason:* if bonds fall with stocks, balanced and leveraged holders must sell both. Target: RV, Correction. 1962. **20%.**
6. **Crowded unwind.** Mean z of 10-day momentum, value and low-beta returns, sign reversed, only when the market's 10-day move is under 1 SD. *Reason:* unrelated strategies losing together in a flat market suggests deleveraging. Target: 5–22-day RV. 1927. **15%.**
7. **Price of immediacy.** Mean z of 22-day industry reversal profit (5-day losers minus winners) and ln(range variance / close-to-close variance). *Reason:* both rise when liquidity suppliers withdraw. VIX forecasts reversal profits, including industry ones [[S](https://www.nber.org/papers/w17653)]; this tests the reverse. Target: 5–22-day RV; its fall from a peak, Bottoming. **15%.**
8. **Selectivity returns at the low.** Drawdown ≥10%, index within 5% of its low, 21-day industry correlation ≤80% of its 63-day maximum. *Reason:* forced sellers sell everything; discrimination means they have finished. Target: Bottoming. 1926. **15%.** It reuses an input that failed alone.
9. **Lenders and owners agree.** min[z(−bank residual return, 126 days), z(3-month change in Baa−Aaa)]. *Reason:* the minimum demands both. Bank equity losses precede credit contraction even without panics [[S](https://www.nber.org/papers/w26908)]. Target: Recession, Bear. 1927. **25%** for Recession, 10% for volatility.
10. **Beta of leadership.** 126-day beta of the top 10 momentum industries minus the bottom 10. High: Correction +. Deeply negative with a negative 24-month market: Rebound +. *Reason:* it measures which way trend followers are leaning. 1928. **15%.** Nearest: `panic_rebound_flag`.
11. **Duration split.** Cross-sectional SD of industry Treasury betas (market-controlled) × 63-day bond volatility. *Reason:* rate shocks hurt most when industries are sorted by rate exposure. Target: 22–63-day RV, sector drawdowns. 1962. **15%.**
12. **Tail not yet in credit.** pct(industry tail index) − pct(Baa−Aaa). *Reason:* slower bond prices should catch up. Target: later spread widening first, then RV. 1926. **10%.**

## How to test

- Baseline: log-HAR with range and downside terms; add implied volatility from 1986.
- Add one signal at a time. Then test one pre-declared equal-weighted average of forecasts from 1, 4, 5, 6 and 7.
- Run #3 separately as a pooled industry panel, clustering by date: run-ups bunch in a few eras.
- Report 1926–62 and 1963–99 separately; the utilities result shows why.
- Pre-register all 12. Items 1 and 8 were shaped by failures already seen, so their pre-2000 results are not fully clean.

**Start with:** 1 and 4 for volatility, 3 for sector crashes, 9 for Recession.

**Gaps:** NBER PDFs refused automated access, so Kelly-Jiang rests on summaries.
