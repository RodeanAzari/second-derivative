# Second Derivative spec: Indicator catalog

Part of the master plan in `CLAUDE.md`. Section numbers are global: "§9c" means section 9c wherever it lives (map in `docs/buildplan.md` §0).

## 8. Indicator catalog

Every indicator in §8 and §9b has a row and a stable id in `research/indicator_registry.csv` (669 rows: section, scope, category or sector, feeds and sign, source, cost, history start, tier, build wave). Use those ids for YAML file names. Fields marked "set at pre-registration" (category, tier, exact threshold) are fixed when the YAML is written, before any test.

### 8.1 MVP set (phase 1 — build these first, ~30)

| id | What | Source / series | Transform | Feeds (sign) | History |
|---|---|---|---|---|---|
| curve_10y3m | 10Y−3M Treasury spread | FRED `T10Y3M` | level; inversion flag; un-inversion after ≥3m inversion | RRS + (inverted), CRS + | 1982 (build earlier from `GS10`−`TB3MS`) |
| curve_10y2y | 10Y−2Y | FRED `T10Y2Y` | level, inversion flag | RRS + | 1976 |
| sahm | Real-time Sahm rule | FRED `SAHMREALTIME` | level; flag ≥0.50 | RRS + | 1959 |
| claims_off_low | Initial claims 4wk avg vs 52wk low | FRED `IC4WSA` (ALFRED) | pct above rolling min; flag ≥20% | RRS +, CRS + | 1967 |
| cont_claims | Continuing claims trend | FRED `CCSA` | yoy | RRS + | 1967 |
| hy_oas_off_trough | HY OAS vs 12m low | ICE via FRED `BAMLH0A0HYM2`. **FRED serves a rolling 3 years only since April 2026**; full history needs a licence (§0 decision 2). Until then: live log only, grade U | distance_from_rolling_min | CRS +, RRS + | 1996 (licensed) |
| hy_oas_peak_turn | HY OAS falling from 3m high | same (same limit) | distance_from_rolling_max (negative) | BTS +, RBS + | 1996 (licensed) |
| baa_spread | Moody's Baa − 10Y (long-history credit proxy) | FRED `BAA10Y` (or `BAA` − `GS10`) | change 6m; distance from min | CRS +, RRS + | 1953 / 1919 |
| ebp | Excess bond premium | Fed CSV `ebp_csv.csv` (store vintages) | level; change 6m | RRS +, CRS + | 1973 |
| nfci | Chicago Fed NFCI | FRED `NFCI` | level; change 13w | RRS +, CRS + ; BTS + when peaking | 1971 |
| fed_tightening | Fed funds 12m change | FRED `DFF` / `FEDFUNDS` | change 12m | CRS + | 1954 |
| ust10_rise | 10Y yield 12m change | FRED `DGS10` | change 12m | CRS + | 1962 |
| real10 | 10Y real yield | FRED `DFII10` | level, change | CRS + | 2003 |
| cpi_reaccel | CPI yoy and 3m annualized vs yoy | FRED `CPIAUCSL` (ALFRED) | yoy; acceleration | CRS +, RRS + | 1947 |
| oil_shock | WTI 12m % change | FRED `DCOILWTICO` (`WTISPLC` monthly earlier) | pct_change 12m; flag ≥+50% | RRS +, CRS + | 1946 (monthly) |
| cape | Shiller CAPE | Shiller dataset | level percentile | CRS + (vulnerability) | 1881 |
| excess_cape_yield | CAPE earnings yield − real 10Y | Shiller + DFII10 / Shiller real rate | level | CRS − (higher ECY = less risk) | 1881 |
| margin_surge | Margin debt yoy and excess over S&P yoy | FINRA (NYSE history pre-2010) | yoy; excess_over | CRS + ; BTS + when yoy < 0 | 1959 (NYSE) / 1997 (FINRA) |
| spx_trend | S&P 500 vs 200-day MA, days below | prices (`^GSPC`) | above_ma; streak | CRS + (below); RBS + (reclaim) | 1928 |
| spx_drawdown | Drawdown from 52w high | prices | drawdown | BTS + (deeper = later stage) | 1928 |
| vol_paradox | Months realized vol far below long-run trend | prices | custom (Danielsson et al. 2018): 12-month vol from monthly returns, one-sided HP trend (λ = 5000 on annual points), below-trend part averaged over 5 years | CRS + | 1928 (values from 1941) |
| vix_level | VIX | FRED `VIXCLS` (VXO 1986+) | level | BTS + (≥40 panic) | 1990 |
| vix_term | VIX / VIX3M | CBOE (`VIX3M`, formerly VXV) | ratio; flag >1.0, >1.2 | BTS + | 2007 |
| vrp | Variance risk premium = VIX²/12 − realized var (monthly) | VIXCLS + prices | custom (Bollerslev et al. 2009); realised variance from daily returns over 30 calendar days | BTS +, RBS + | 1990 |
| aaii_bears | AAII bears %, bull-bear spread | AAII (download) | level; flag bears >50% | BTS + ; CRS + when bulls extreme | 1987 |
| absorption | Absorption ratio of industry returns (top 1/5 of eigenvectors) | Ken French daily industries | custom (Kritzman et al. 2011), use 15d vs 1y change | CRS + | 1926 |
| industry_runup | Max industry 2y return, raw and net of market (both must be high), among industries up 50%+ over 5y with 10+ firms | Ken French 49 industries (daily returns; monthly firm counts) | custom (Greenwood, Shleifer & You 2019). Their volatility, turnover, age and issuance need stock-level data and are not built; their acceleration is the variant `industry_runup_accel` (next row) | CRS +, Theme + | 1926 (values from 1931) |
| industry_runup_accel | Variant of `industry_runup`: largest acceleration (2y raw return minus its first year, the paper's R(t−24,t) − R(t−24,t−12)) among industries in a 100%+ run-up under the same rules; 0 when none | Ken French 49 industries (daily returns; monthly firm counts) | custom (Greenwood, Shleifer & You 2019, Tables 4 and 7) | CRS +, BRS + | 1926 (values from 1931) |
| permits | Building permits off 12m high | FRED `PERMIT` (ALFRED) | distance_from_rolling_max | RRS + | 1960 |
| temp_help | Temp help employment yoy | FRED `TEMPHELPS` (ALFRED) | yoy | RRS + (falling) | 1990 |
| labels | NBER recession dates | FRED `USREC` (labels only, not features) | — | — | 1854 |

Credit in the MVP therefore rests on `baa_spread`, `ebp` and `nfci` (free, long history; the last two carry `lookahead_risk`, §5). Add `baa_spread_peak_turn` (Baa−10Y falling from its 3-month high; BTS +, RBS +) as the free stand-in for `hy_oas_peak_turn`, and build `vol_touch_prob` (§8.4 final pass) in phase 1 because it is also a baseline.

### 8.2 Phase 2 and beyond (full catalog — details and citations in the build plan doc)

**1. Macro and recession:** NY Fed yield-curve recession probability; Sahm AND claims-momentum composite (8 for 8 since 1969); Conference Board LEI 3Ds rule (low weight — false alarm 2022–24); ISM manufacturing & new orders minus inventories (not on FRED; S&P Global/ISM headlines); payrolls 3m avg (ALFRED first prints).

**2. Credit & conditions:** CCC OAS (`BAMLH0A3HYC`), BBB OAS (`BAMLC0A4CBBB`) (both ICE: same 3-year limit on FRED as the HY spread, §0 decision 2), SLOOS net % tightening C&I (quarterly; 4 qtrs >20% net tightening), junk share of issuance in hot sectors, credit-vs-equity divergence flag (spreads widening while index at highs), AI-infrastructure CDS basket (CoreWeave, Oracle, SoftBank — paid/press).

**3. Monetary/rates/energy:** Fed balance sheet `WALCL`; global yields (JGB 10Y, UK gilts); term premium (NY Fed ACM). Rule: first Fed cut is NOT a buy signal by itself (2001: 645 days to bottom; 2007: 538).

**4. Valuation & capex:** Buffett indicator (Z.1 equities / GDP); market cap / corporate profits (`CP`); forward P/E (FactSet, paid); hyperscaler capex / operating cash flow (filings); AI revenue vs AI capex.

**5. Leverage & speculative flows:** net free credit (cash − margin debt; record low = fragile); hedge fund gross/net leverage (prime broker, press only); leveraged ETF rebalancing; aggregate short interest (see §8.3 — high predicts LOWER 12m returns; squeeze effect only days–weeks); IPO issuance & retail allocation; equity fund flows (ICI); household equity allocation (Z.1).

**6. Breadth & trend:** A-D line vs index divergence; top-10 concentration; % of S&P stocks 10%/20% below 52w high; Hindenburg Omen clusters (low weight; ~75% false signals); % of S&P stocks above 200-day (<18–20% = washout; needs survivorship-free constituent data); leading-sector relative strength (SOX/SPX).
   **90% days (Lowry/Desmond 2002) — implement as a 4-step sequence:**
   1. *Panic cluster:* count 90% downside days in last 30 trading days (needs ≥90% of NYSE down volume AND ≥90% of points lost). One isolated day = no long-term meaning; ≥2 = decline likely not finished. → CRS/Decline.
   2. *Bottom confirmation:* 90% upside day, or two back-to-back 80% upside days, within ~5–10 trading days of last panic day (~half of major reversals confirmed within 5 days of the low; slow confirmation is weak). → BTS.
   3. *Double 9-to-1 up days (Zweig):* two 90% up-volume days within 65 trading days (avg +5.2% next 60 days vs +1.1%, 1942–2006). → RBS.
   4. *Credit filter:* HY spreads stop widening during confirmation (screens out 2008-style bear rallies: Sep 30, Oct 13, Dec 30 2008 all failed). → BTS filter.
   Zweig Breadth Thrust: 10-day EMA of advancers/(adv+dec) from <0.40 to >0.615 within 10 days → RBS.
   Data: NYSE up/down volume & points (StockCharts $NYUPV/$NYDNV, Barchart, WSJ; Lowry history is paid). Ask owner before buying.

**7. Sentiment/vol/options:** BofA FMS cash (≤4% sell rule; press only); BofA Bull & Bear (>8 sell, <2 buy); CBOE equity put/call; sector call skew; CBOE SKEW (low weight); UMich sentiment (`UMCSENT`).

**8. Insiders/politics/theme:** aggregate insider buy/sell ratio from SEC Form 4 open-market trades (Seyhun: buying surges at bottoms) → BTS; congressional trades (exclude or near-zero weight; NBER 2026 finds they resemble uninformed retail); leadership-only trades (low); presidential/midterm cycle (seasonal tilt only, not significant); policy risk to theme (data-center moratoria, AI regulation, export controls); EPU index; AI theme gauges: capex guidance revisions, DRAM/GPU rental pricing, KOSPI/SK Hynix/Samsung as canary, mega-IPO aftermarket.

**9. Positioning & flows (expanded):** GVIP/SPY ratio (hedge fund VIP crowding, free); most-shorted basket proxy (from FINRA SI); 13F concentration (45-day lag); CFTC TFF asset-manager net long E-mini (weekly, free; leveraged-funds net is NOT a reliable contrarian signal); **CTA exposure proxy** (replicate: MA-crossover trend model on S&P futures over 1/3/12 months); **vol-control exposure proxy** (target vol ÷ realized 1m/3m vol); dealer gamma (SqueezeMetrics GEX/DIX); 0DTE share; NAAIM (>100 levered, <25 washed out); Rydex ratio; money market fund assets (ICI, FRED); buybacks & blackout windows; TIC foreign flows; retail small-lot call buying; securities lending utilization (paid).

**10. Liquidity/funding/dollar:** MOVE index (<80 calm, >120 stress; MOVE/VIX ratio); SOFR − EFFR spikes (`SOFR`, `EFFR`); bank reserves `WRESBAL`, reverse repo `RRPONTSYD`; Fed net liquidity (WALCL − TGA `WTREGEN` − RRP); broad dollar `DTWEXBGS`; cross-currency basis (paid); Treasury auction tails; ACM term premium; M2 `M2SL`.

**11. Earnings:** revision breadth (up/total, 4wk; <0.35 broad collapse) incl. ex-top-10 version; forward EPS trend; negative guidance ratio; beat vs revenue-beat gap; profits/GDP; capex vs FCF in leading sector; stock reaction to beats (beats sold off = exhaustion); bankruptcies/default rates.

**12. Global/cross-asset/consumer:** copper/gold ratio; cyclicals vs defensives; Russell 2000 / S&P 500; global PMI & Korea/Taiwan export orders; SIA semiconductor billings; China credit impulse; bitcoin/speculative assets; card delinquencies (`DRCCLACBS`, NY Fed HHDC; >4% stress); permits; temp help; real retail sales; Conference Board expectations gap.

### 8.3 Research-backed indicators (academic papers)
| Paper | Indicator | Finding | Feeds |
|---|---|---|---|
| Greenwood, Shleifer & You, JFE 2019 "Bubbles for Fama" | Industry run-up + vol, issuance, acceleration, new-vs-old firms | Crash (−40% in 2y) prob ~20% at +50% net run-up → ~53% at +100% → ~80% at +150%; run-ups don't predict low average returns | CRS, Theme |
| Phillips, Shi & Yu, IER 2015 (GSADF) | Real-time explosive-price detector on S&P price/dividend and sectors | Identified historical exuberance/collapse episodes 1871–2010 | CRS (bubble flag) |
| Sornette LPPLS confidence | Super-exponential acceleration | Some ex-ante hits (1987, dot-com, subprime); mixed record, fit-sensitive | CRS (experimental, low weight) |
| Chen, Hong & Stein, JFE 2001 | Turnover vs 6m trend + strong 36m returns | Predicts negative skewness (crash-proneness); weaker at index level | CRS |
| Greenwood, Hanson, Shleifer & Sørensen, JF 2022 | "Red zone": high 3y credit growth + high asset price growth (business or household) | ~40% chance of crisis within 3y vs ~7% normally (42 countries, 1950–2016) | RRS, CRS |
| Gilchrist & Zakrajšek, AER 2012 | Excess bond premium | Strong recession predictor; Fed publishes monthly with model probability | RRS, CRS |
| Danielsson, Valenzuela & Zer, RFS 2018 | Prolonged unusually low volatility | Predicts banking crises in/out of sample (60 countries, up to 211 yrs); high and low vol raise stock-crisis risk | CRS |
| Adrian, Boyarchenko & Giannone, AER 2019 | Growth-at-risk from NFCI (quantile regression) | Financial conditions move the lower tail of GDP growth, not the median | RRS |
| Rapach, Ringgenberg & Zhou, JFE 2016 | Detrended aggregate short interest | "Arguably the strongest known predictor"; ~13% annual R² in and out of sample; high SI → lower returns | CRS (12m) |
| Bollerslev, Tauchen & Zhou, RFS 2009 | Variance risk premium | High VRP → high quarterly returns; >15% of quarterly variation 1990–2005, >25% with P/E | BTS, RBS |
| Huang, Jiang, Tu & Zhou, RFS 2015 | Aligned sentiment (PLS of 6 Baker-Wurgler proxies) | ~5x in-sample, ~10x OOS R² vs Baker-Wurgler; data public to 2014 (Mendeley), rebuild after | CRS |
| Kritzman, Li, Page & Rigobon, JPM 2011 | Absorption ratio | Most major drawdowns preceded by spikes; changes matter more than level; not every spike → drawdown | CRS |
| Kritzman & Li, FAJ 2010 | Turbulence index (Mahalanobis) | Turbulence preceded by rising systemic risk | Decline |
| Daniel & Moskowitz, JFE 2016 | Panic-state rebound flag: after decline + high vol, loser-led rally | Momentum crashes coincide with rebounds in panic states | RBS |
| Goyal & Welch, RFS 2008; Campbell & Thompson, RFS 2008 | — (method) | Most predictors fail OOS; sign restrictions help modestly | Design rules |

### 8.4 Expanded candidate basket (research sweep, 2026-11-08)
The owner asked for the largest possible basket, including overlooked, unconventional and implausible indicators and indicator combinations, because everything is tested and only survivors are used. The full list is in **`research/candidate_indicators.md`** (with `research/candidate_indicators.csv`): **331 unique candidates** beyond §8.1–8.3 and §9b, each with definition, expected sign per score, mechanism, evidence and links, data source, cost, history start, testing tier and verification status.

| Stream | Count | Examples |
|---|---|---|
| Academic and behavioral research | 75 | near-term forward spread, cay, tail risk, SVIX, implied correlation, analyst long-term growth expectations, equity share of issues, electricity usage, output gap, NVIX, CATFIN, credit-market sentiment, Halloween effect, lunar and geomagnetic effects |
| Alternative and real-time data | 62 | WARN notices, state labor-stress breadth, withheld tax receipts, heavy truck and RV sales, Beige Book and WSJ topic attention, Google search fear index, WallStreetBets activity, private-market secondary prices |
| Sector, theme, crypto and policy | 69 | stablecoin supply, crypto funding rates and liquidations, trade and monetary policy uncertainty, Fed Chair vocal tone, theme renaming and thematic ETF launches, AI vendor financing, deposit betas, bank-credit booms, PJM capacity prices |
| Market plumbing, funding and credit structure | 31 | VVIX, VIX futures positioning, Treasury settlement fails, paper-bill spread, Fed swap lines, carry-trade risk reversals, leveraged-loan prices, covenant-lite share, fallen angels |
| Combinations (tier P) | 81 | EBP × flat curve, valuation × tightening, leverage × volatility jump, credit boom × low spreads, spot-up vol-up, low VIX × rising VVIX, dollar up × yields down, sector-specific pairs |
| Meta-indicators (tier M) | 6 | share of indicators in warning, share accelerating, indicator disagreement, combination forecast, technical + fundamental PCA, vulnerability × trigger |
| Negative controls (tier N) | 7 | Super Bowl, Twitter mood, hemline, skyscraper, mutual-fund cash, random walks, shuffled dates — must fail. Built (2026-11-24): Super Bowl, random walks, block-shuffled and 24-month-lagged real indicators, run with every scorecard run (`backtest/controls.py`); hemline, skyscraper, mutual-fund cash and Twitter mood not built (no free data, judgment-dated, or paid) |

Rules: every candidate is pre-registered and tested under §10b.10 (tiered hurdles, replication, graveyard). Build in waves: (1) free, long-history tiers A/B (137 candidates free with history to 1990 or earlier) in phase 2; (2) combinations and meta-indicators from their components; (3) paid sources (65 candidates) only after owner approval; (4) short-history alternative data (113 start in 2000 or later) tested on the events available and run live. **107 citations and 98 history start dates still need checking** (research budgets ran out during the sweep), and several signs conflict (listed at the top of the file); settle them before freezing YAMLs.

**Final-pass additions (2026-11-10):** 23 more candidates in `research/final_pass_additions.md`, aimed at the thinnest targets. Before them the basket had 231 Correction Risk candidates but only 10 for Rebound and 14 for Bear Risk. They add rebound confirmations (half the decline recovered, time since the low, breadth thrusts, volatility curve normalising, primary markets reopening, cyclicals leading off the low), bear-versus-correction discriminators (earnings recession, speed of the first 10%, a correction with weakening jobs or confirming credit, recession risk × valuation) and a few gaps (Fed FCI-G, industry and global breadth, merger waves, option-to-stock volume, the volatility-only estimate). **No further indicator sweeps before phase 2 results:** with about 25 training events, each extra candidate raises the bar every other candidate has to clear (§10b.10).

**Market mood (owner decision 2026-11-21).** A fear-and-greed gauge of our own, built on the common seven-part design (CNN; The Trading Tools v3), from the parts we can build from free data: `mood_momentum` (S&P 500 vs its 125-day average), `mood_vix_gap` (VIX vs its 50-day average), `mood_credit_demand` (Baa − 10-year, 20-day change; stands in for junk-bond demand), `mood_safe_haven` (S&P 500 minus 10-year Treasury return over 20 days) and `mood_put_call` (Cboe total put/call, 5-day average). `market_mood` (tier M) is the equal-weight mean of their trailing 252-day mid-rank percentiles, oriented so 0 = extreme fear and 100 = extreme greed, published when at least 3 parts are fresh. New-highs-minus-new-lows and up-volume breadth are left out until their history is bought (§0 decision 5); adding them later is a new version (`market_mood_v2`), never a silent change. It is a display gauge first: its Bottoming and Correction Risk signs are tested like any candidate, it gets weight in a score only if it earns a grade, and the name "Fear & Greed" is not used (CNN's product name, §0 decision 6). Its one other use is the `vol_har_iv_mood` rung of the volatility ladder (§20.3).
