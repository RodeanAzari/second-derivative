# Second Derivative spec: Sector scores and sector indicators

Part of the master plan in `CLAUDE.md`. Section numbers are global: "§9c" means section 9c wherever it lives (map in `docs/buildplan.md` §0).

## 9b. Sector scores and sector indicators

**Why (owner's requirement, 2026-11-08):** risk is not uniform. In the November 2026 selloff the damage was concentrated in tech and especially AI, while (per the owner's observation; verify from prices) mining, consumer staples and healthcare held up much better. Users must be able to open any sector and see its own correction, relative, bottoming and rebound scores, driven by indicators shared with the market plus indicators specific to that sector.

### Sector list (v1)
Sectors may overlap (AI infrastructure, semiconductors and Big Tech share names); each is scored independently. History proxy = Ken French 49-industry daily portfolios (free, from 1926; no written commercial licence, so used for internal research and backtests only and never shown raw, owner 2026-12-01) for training/backtest; live = sector ETF or a rules-based basket.

| id | Sector | Live series | History proxy (French 49) | Notes |
|---|---|---|---|---|
| `ai_infra` | AI infrastructure | rules-based basket: companies with a majority of revenue/capex tied to AI data centres (GPUs/accelerators, AI networking, memory for AI, GPU clouds, data-centre power/cooling); point-in-time membership | Chips + Hardw (proxy only) | Short true history (meaningful from ~2016; most names since 2023). Show "Experimental · short history" badge until it passes its own test |
| `semis` | Semiconductors | SMH / SOXX (SOX index from 1994) | Chips | |
| `big_tech` | Big Tech (mega-cap platforms) | top 7 US companies by market cap in tech + communication services, point-in-time | Hardw + Softw + BusSv (proxy) | Overlaps AI; drives index concentration |
| `software` | Software | IGV | Softw | |
| `energy` | Energy (oil & gas) | XLE | Oil | |
| `precious_miners` | Gold & silver miners | GDX (from 2006) | Gold | Often moves against the market; liquidations still hit it (2008) |
| `metals_materials` | Base metals, mining & materials | XME / XLB | Mines + Steel + Chems | |
| `staples` | Consumer staples | XLP | Food + Soda + Beer + Smoke + Hshld | Defensive |
| `retail_discretionary` | Retail & consumer discretionary | XRT (equal weight) / XLY | Rtail + Clths + Meals | |
| `industrials` | Industrials & transports | XLI / IYT | Mach + ElcEq + Trans + Aero | |
| `healthcare` | Healthcare & pharma (biotech flagged separately) | XLV (XBI for biotech view) | Hlth + MedEq + Drugs | Defensive; policy-driven |
| `financials` | Banks & financials | XLF / KRE (regional banks) | Banks + Insur + Fin | |
| `utilities` | Utilities | XLU | Util | Bond-like; now also AI-power linked |
| `reits` | Real estate (REITs) | VNQ / XLRE | RlEst (proxy; verify REIT coverage) | Rate-sensitive |
| `homebuilders` | Homebuilders & housing | ITB / XHB | Cnstr + BldMt (proxy) | |

Adding a sector = one `config/sectors/<id>.yaml` (name, live series or basket rule, history proxy, threshold, indicator list, market-layer exposures and signs).

### Sector scores
| Score | Target (label) |
|---|---|
| **Sector Correction Risk** | P(sector drawdown ≥ T_s within 12 months), T_s = sector threshold below |
| **Relative Risk** | P(sector trails the S&P 500 total return by ≥10 percentage points over the next 12 months) — captures "the selloff hits this sector much harder than the market" |
| **Sector Bottoming** | Same definition as market BTS (§10), applied to the sector during an active drawdown ≥ T_s |
| **Sector Rebound** | Same definition as market RBS (§10), applied to the sector |
| **Relative Opportunity** (added 2026-12-02) | P(sector beats the market total return by ≥10 percentage points over the next 12 months): the mirror of Relative Risk, for "cheap and ignored" sectors |
| **Long-run Relative Opportunity** (added 2026-12-02) | P(sector beats the market total return by ≥20 percentage points over the next 36 months); research finds the cheap-and-unloved effect mostly at 3-5 years, so both horizons are tested and reported side by side |

No per-sector recession score: show each sector's **recession sensitivity** as a fact (median drawdown during past NBER recessions) next to the market Recession Risk.

**Threshold T_s (volatility-scaled, frozen in YAML before training):** T_s = 10% × (σ_sector / σ_S&P 500), σ = annualised daily-return volatility over the training period, rounded to the nearest 5%, floor 10%, cap 30%. So a 10% fall in staples and a ~20% fall in semiconductors count as comparable "corrections". Display the threshold with the score ("Chance of a 20%+ drop within 12 months"). Also report P(≥10%) for every sector for like-for-like comparison.

### Model: three layers
1. **Market layer** — the 12 market category scores (§7), identical for every sector, entering each sector's model with **sector-specific exposures** (e.g., real yields matter a lot for software, REITs and utilities; oil shocks raise risk for airlines/retail but lower it for energy). Exposure signs are fixed per sector in YAML before fitting; magnitudes are calibrated on training data within limits.
2. **Generic sector layer** — the same recipe computed on each sector's own data (list below).
3. **Sector-specific layer** — indicators that only matter for that sector (lists below).

Prior weights: market 40%, generic sector 30%, sector-specific 30%; calibration may move each ±50% (same rules as §7: fixed signs, average within layers first, no single indicator dominates). Indicators with too little history are excluded (`min_history_months`) and the sector's score falls back to the remaining layers, with the badge "reduced inputs".

**Calibration with few events:** fit sector models as a pooled panel (all sectors together, sector fixed effects and sector-specific exposures) so rare events in one sector borrow strength from others. Report per-sector calibration; where a sector has <8 positive events in training, show a percentile instead of a probability.

**Consistency check (warning, not a constraint):** the market-cap-weighted average of sector Correction Risk at the 10% threshold should broadly track market CRS; log large gaps for review.

**Display after the phase-3b gate (owner, 2026-12-08):** the gate was not met in any sector (`reports/phase3b_gate.md`), so the six sector scores and Theme Stress are computed, cached and logged but **not shown**. Sectors appear as history: base rates, past declines and the sector analogs below. The sector risk ranking is no sector score: it passed its own gate (`reports/sector_ranking_v1.md`) and is shown as an order (2026-12-30), with two figures derived from the French returns (yearly volatility, fall against the market). They are shown in the private app only; the returns themselves never are. A sector score returns to display only by passing a new pre-registered gate (`spec/decisions.md`).

**Sector analogs (phase 3b step 7):** shown as history, not as a forecast, labelled "no forecast skill" beside the equal-weight benchmark, as the market analogs are (owner, 2026-12-01). Build a per-sector event library (sector declines ≥ T_s/2) and run the same snapshot + trendline matching (§9) on sector layers. Example matches for AI infrastructure: 2000 internet hardware, 2018 semis, 2022 semis, Jul 2024 AI pullback. **Built 2026-12-08** for the 13 tested sectors (`analog/sector.py`, `uv run sd analog --sector <id> --as-of`): trendline on the six sector score paths, snapshot on their distinct category scores, episodes = the sector's declines of T_s/2+ (choices in `spec/decisions.md`).

**Crowding and valuation, batch 4b (2026-12-02).** Tested from the French files: dividend yield and price-to-book against the market, net share issuance, the sector's share of listed firms and of the market's value. **Trading volume and option activity by sector** have no free history before 2000, so they are live-only context: from sector-ETF volume and options once the data vendor is chosen (§0 decision 3), each against its own history, grade U until a live record exists. The sector page shows them on one chart with the sector's valuation over time (owner, 2026-12-02); the shown valuation needs a licensed source, since French data is never shown.

### Generic sector layer (computed for every sector)
| Indicator | Source | Raises sector correction risk when |
|---|---|---|
| Sector vs its 200-day average; days below | prices | below, and persistently |
| Sector drawdown from 52-week high | prices | deeper (also feeds BTS) |
| Relative strength vs S&P 500, 3/6/12 months | prices | leadership breaks: 6m RS falls from top decile |
| Sector run-up net of market, 2 years, with volatility and acceleration (Greenwood-Shleifer-You) | prices (+ issuance where available) | net run-up ≥ +50% / +100% (crash probability rises steeply) |
| Explosive-price test (GSADF) on sector price | prices | bubble flag on |
| Sector realised volatility vs its own long-run level (vol paradox) | prices | unusually low for long, then rising |
| Correlation/absorption of sector stocks | constituent prices | correlation rising sharply |
| Breadth inside the sector: % of constituents above 200-day, % at 52-week lows | constituent prices (survivorship-free) | narrowing while sector index near highs |
| Valuation vs own history and vs market (forward P/E or P/S) | paid (FactSet) or filings-based; phase 2 | top decile vs own history |
| Earnings revision breadth for the sector | paid (FactSet/LSEG); phase 2 | below 0.35 or falling fast |
| Short interest in sector (detrended) | FINRA short interest by ticker, aggregated | high (Rapach et al.: lower future returns); spikes from low also matter |
| Sector ETF fund flows / shares outstanding change | ETF issuer data (free daily shares outstanding) | heavy inflows near highs (crowding); outflows after decline → BTS |
| Hedge fund crowding in sector | 13F concentration (45-day lag), press | top decile |
| Implied volatility of sector ETF options and call skew | Cboe / options data (paid for history) | IV rising with price at highs; extreme call skew |
| Insider buy/sell ratio for sector companies | SEC Form 4 by SIC code | heavy selling near highs; buying surge → BTS |
| Sector credit spread (sector HY/IG OAS or sector bond ETF yield gap) | ICE sector OAS (licensed) or bond ETFs | widening off lows |
| Recession sensitivity (fact, not an input) | history | shown as context |

### Sector-specific indicators
Effect column: **↑** = raises that sector's correction risk when the condition holds; **↓** = lowers it. Verify every series ID at build time; mark paid/licensed sources and ask the owner before buying.

**AI infrastructure (`ai_infra`)**
| Indicator | Source | Effect |
|---|---|---|
| Hyperscaler capex guidance revisions (MSFT, GOOGL, AMZN, META, ORCL) | earnings calls, 10-Q/10-K | ↑ when cuts or "digestion" language appear; ↑ also when capex keeps rising faster than cash flow |
| Hyperscaler capex / operating cash flow | filings | ↑ above ~80% (Nov 2026: ~92%) |
| Debt-financed share of AI capex; AI data-centre bond and private-credit issuance | filings, press, issuance data | ↑ when rising fast (leverage enters the theme) |
| CDS / bond spreads of AI-infrastructure borrowers (e.g., CoreWeave, Oracle) | paid CDS data or bond prices; press | ↑ when widening (Nov 2026: CoreWeave >1,000bp, Oracle record 288bp) |
| GPU rental price index (H100/B-class hourly rates) | paid/press indices | ↑ when falling fast (oversupply) |
| AI revenue vs AI capex gap | filings, analyst estimates | ↑ when gap widens |
| Leading AI chip vendor data-centre revenue growth (2nd derivative) | quarterly results | ↑ when growth decelerates sharply |
| Customer concentration of AI suppliers | filings | ↑ when top customers' share rises |
| AI basket net run-up (2 years) vs market | prices | ↑ at +100% and above |
| AI basket breadth: share of names above 200-day | basket prices | ↑ when narrowing at highs |
| Mega-IPO aftermarket (AI IPOs trading below offer) | prices | ↑ when recent AI IPOs break issue price |
| Retail call buying and call skew in AI names | options data (paid) | ↑ at extremes |
| Hedge fund net exposure to AI names | prime broker notes (press only) | ↑ when crowded; rapid unwinds (Oct 2026) confirm stress |
| Korea/Taiwan memory and chip names (SK Hynix, Samsung, KOSPI) as canary | prices | ↑ when they fall on good news |
| Data-centre power constraints: interconnection queues, power prices | ISO/RTO data, EIA | ↑ when power limits slow buildout |
| Policy events: data-centre moratoria, AI regulation, export controls, energy-use rules | manual event flags | ↑ on adverse events (Nov 2026 midterm trigger) |
| Real 10-year yield (long-duration valuation) | FRED `DFII10` | ↑ when rising |

**Semiconductors (`semis`)**
| Indicator | Source | Effect |
|---|---|---|
| Global semiconductor sales, 3-month average yoy (and its change) | SIA/WSTS monthly | ↑ when growth peaks and rolls over |
| TSMC monthly revenue yoy | TSMC (released ~10th of month) | ↑ on deceleration |
| Korea semiconductor exports (incl. first-20-days release) | Korea customs / MOTIE | ↑ on deceleration; very timely |
| Taiwan export orders, electronics | Taiwan MOEA | ↑ on deceleration |
| Memory prices: DRAM and NAND contract/spot | TrendForce/DRAMeXchange (paid) | ↑ when falling |
| Chip inventory days at makers and distributors | filings | ↑ when rising |
| Semiconductor equipment billings (North America, Japan book-to-bill) | SEMI, SEAJ | ↑ when falling |
| US industrial production: semiconductors and electronic components | FRED `IPG3344S` (verify) | ↑ on deceleration |
| Chip lead times | press (broker surveys) | ↑ when shrinking from highs (double-ordering unwinds) |
| China revenue share and export-control actions | filings, event flags | ↑ on new restrictions |
| SOX vs S&P 500 relative strength and SOX breadth | prices | ↑ when leadership breaks |
| Global manufacturing PMI new orders | S&P Global (headlines free) | ↑ when falling below 50 |

**Big Tech (`big_tech`)**
| Indicator | Source | Effect |
|---|---|---|
| Top-10 share of S&P 500 market cap | index data | ↑ at record concentration (Nov 2026: ~41%) |
| Big Tech capex / operating cash flow and free-cash-flow yield vs real 10Y | filings, FRED `DFII10` | ↑ when FCF yield falls below real yield |
| Earnings revision breadth, Big Tech only | paid | ↑ when falling |
| Cloud revenue growth (AWS, Azure, Google Cloud) | quarterly results | ↑ on deceleration |
| Digital advertising growth | company results, industry reports | ↑ on deceleration |
| Antitrust and regulatory actions (DOJ/FTC, EU DMA, app-store rulings) | event flags | ↑ on adverse rulings |
| Broad dollar | FRED `DTWEXBGS` | ↑ when dollar rises fast (foreign revenue) |
| Buyback pace | filings | ↓ when strong; ↑ when cut |
| Crowding: GVIP vs SPY, 13F concentration | prices, SEC | ↑ when crowded |
| Single-stock implied vol of mega-caps vs VIX | options data | ↑ when mega-cap IV rises above index IV |

**Software (`software`)**
| Indicator | Source | Effect |
|---|---|---|
| Real 10-year yield | FRED `DFII10` | ↑ when rising (long-duration cash flows) |
| Billings / remaining performance obligations growth | filings | ↑ on deceleration |
| Net revenue retention (median, public SaaS) | filings | ↑ when falling |
| Seat-based revenue at risk from AI agents (disruption narrative) | filings, event flags | ↑ when customers cut seats |
| Enterprise IT spending surveys | Gartner/press | ↑ when budgets cut |
| Tech layoffs and hiring (software job postings) | press, Indeed Hiring Lab | ↑ when customer headcount falls |
| Median "rule of 40" and valuation (EV/sales) vs history | filings, prices | ↑ at high valuation with falling growth |

**Energy (`energy`)**
| Indicator | Source | Effect |
|---|---|---|
| WTI and Brent price, 12-month change | FRED `DCOILWTICO`, `DCOILBRENTEU` | ↑ when prices fall sharply; ↓ when rising (the opposite of the market) |
| Futures curve: front month vs 12-month WTI (backwardation/contango) | EIA / exchange data | ↑ when the curve flips to contango (oversupply) |
| US crude inventories vs 5-year average | EIA weekly (`WCESTUS1`) | ↑ when building above average |
| Rig count | Baker Hughes weekly | context: rising supply ↑ medium-term risk |
| OPEC+ spare capacity and quota decisions | OPEC, IEA, event flags | ↑ when OPEC+ adds supply |
| Refining crack spreads (3-2-1) | EIA / exchange data | ↑ for refiners when falling |
| Natural gas price | FRED `DHHNGSP` | ↑ for gas producers when falling |
| Global demand: China crude imports, global PMI | customs, S&P Global | ↑ when weakening |
| Geopolitical risk index (Caldara-Iacoviello) | public dataset | ↓ short-term (supply risk lifts prices); ↑ when risk premium unwinds |
| Energy HY spreads | ICE sector OAS (licensed) | ↑ when widening |
| Energy capex discipline and free-cash-flow yield | filings | ↑ when capex surges |
| Strait of Hormuz / sanctions events | event flags | price shock: ↓ for producers, ↑ for consumers of oil |

**Gold & silver miners (`precious_miners`)**
| Indicator | Source | Effect |
|---|---|---|
| Gold price trend and 12-month change | LBMA/COMEX (licensed; FRED no longer carries LBMA gold) | ↑ when gold rolls over |
| Real 10-year yield | FRED `DFII10` | ↑ when real yields jump |
| Broad dollar | FRED `DTWEXBGS` | ↑ when dollar surges |
| Miners vs gold ratio (GDX / GLD) | prices | ↑ when miners lag gold (cost pressure) |
| All-in sustaining cost vs gold price (margin) | filings | ↑ when margin shrinks |
| Central-bank gold buying | World Gold Council quarterly | ↓ when strong |
| Gold ETF holdings and flows | World Gold Council | ↑ on outflows |
| CFTC managed-money net long in gold | CFTC COT | ↑ when crowded |
| Gold / silver ratio | prices | context |
| Forced-liquidation risk: VIX spike + margin calls market-wide | market layer | ↑ (miners fell sharply in late 2008 despite gold's role) |

**Base metals, mining & materials (`metals_materials`)**
| Indicator | Source | Effect |
|---|---|---|
| Copper price, 6/12-month change | FRED `PCOPPUSDM` (monthly) / exchange daily | ↑ when falling |
| Copper / gold ratio | prices | ↑ when falling (growth fears) |
| China credit impulse, China manufacturing PMI, property starts | PBoC/NBS, press | ↑ when contracting |
| LME / COMEX inventories | exchange data (LME delayed public) | ↑ when building |
| Global manufacturing PMI new orders | S&P Global | ↑ below 50 and falling |
| Broad dollar | FRED `DTWEXBGS` | ↑ when rising |
| Chemical Activity Barometer | American Chemistry Council monthly | ↑ when falling |
| Steel prices / capacity utilisation | press, AISI weekly | ↑ when falling |
| Battery metals (lithium, nickel) prices | press/paid | ↑ for that sub-industry when falling |

**Consumer staples (`staples`)**
| Indicator | Source | Effect |
|---|---|---|
| Input-cost inflation: PPI for processed foods and feeds, agricultural commodities, packaging | FRED `WPU02` (verify), commodity prices | ↑ when costs rise faster than prices |
| Volume vs price growth (pricing power fading) | company results | ↑ when volumes turn negative |
| Relative valuation vs S&P 500 (defensive premium) | filings, prices | ↑ when premium is at highs (crowded defensives) |
| 10-year yield (bond-proxy behaviour) | FRED `DGS10` | ↑ when yields rise fast |
| Private-label share and consumer trade-down | industry data, results | ↑ when rising |
| GLP-1 adoption (snack/beverage demand) | event flags, surveys | ↑ structural headwind |
| Broad dollar (foreign sales) | FRED `DTWEXBGS` | ↑ when rising |
| Defensive rotation flows | ETF flows | ↓ during market stress (staples usually fall less) |

**Retail & consumer discretionary (`retail_discretionary`)**
| Indicator | Source | Effect |
|---|---|---|
| Real retail sales, 3-month trend | FRED `RRSFS` | ↑ when falling |
| Real disposable income growth | FRED `DSPIC96` | ↑ when falling |
| Personal saving rate | FRED `PSAVERT` | ↑ when very low (no cushion) |
| Consumer sentiment and expectations | FRED `UMCSENT`; Conference Board | ↑ when falling |
| Credit card and auto delinquencies | FRED `DRCCLACBS`; NY Fed household debt | ↑ when rising (>4% card stress) |
| Student-loan delinquencies | NY Fed | ↑ when rising |
| Gasoline prices | FRED `GASREGW` | ↑ when rising sharply |
| Retail inventories-to-sales | FRED `RETAILIRSA` | ↑ when rising |
| Initial jobless claims | FRED `IC4WSA` | ↑ when rising off lows |
| Tariffs and import costs | event flags, import price index | ↑ on new tariffs |
| Equal-weight retail (XRT) vs S&P 500 | prices | ↑ when lagging |

**Industrials & transports (`industrials`)**
| Indicator | Source | Effect |
|---|---|---|
| ISM manufacturing and new orders minus inventories | ISM (headlines) | ↑ when below 50 / negative |
| Core capital goods orders (nondefense ex aircraft) | FRED `NEWORDER` | ↑ when falling |
| Industrial production | FRED `INDPRO` | ↑ when falling |
| Cass Freight Index shipments yoy | Cass (monthly, free) | ↑ when negative |
| Rail carloads and intermodal | AAR weekly | ↑ when falling |
| Truck tonnage | ATA | ↑ when falling |
| Dow Transports vs Dow Industrials (divergence) | prices | ↑ when transports fail to confirm highs |
| Order backlogs (aerospace, electrical equipment) | filings | ↓ when large; ↑ when cancellations rise |
| Infrastructure and defence spending, tariffs | event flags, budget data | ↓ with new spending; ↑ with trade shocks |
| Data-centre construction spending (electrical equipment demand linked to AI) | Census construction spending | ↑ when AI capex is cut (AI spill-over) |

**Healthcare & pharma (`healthcare`)**
| Indicator | Source | Effect |
|---|---|---|
| Drug-pricing and coverage policy (Medicare negotiation, Medicaid changes, tariffs on pharma) | event flags | ↑ on adverse policy |
| Election and legislative calendar | event flags | ↑ around adverse outcomes |
| Managed-care medical cost ratios / utilisation trends | filings | ↑ for insurers when costs rise |
| Patent-cliff exposure (revenue losing exclusivity in 3 years) | filings | ↑ when high |
| Biotech funding window: XBI trend, IPOs, follow-ons | prices, issuance data | ↑ for biotech when closing |
| FDA approval flow and policy changes | FDA, event flags | ↑ on slowdowns |
| Relative valuation vs S&P 500 | prices, filings | ↑ when premium high |
| Defensive rotation | ETF flows | ↓ during market stress |

**Banks & financials (`financials`)**
| Indicator | Source | Effect |
|---|---|---|
| Yield curve slope (10Y−3M) | FRED `T10Y3M` | ↑ when deeply inverted (margin squeeze) |
| Deposit growth / outflows | FRED `DPSACBW027SBOG` (H.8) | ↑ on outflows |
| Lending standards (SLOOS) | Fed quarterly | ↑ when tightening |
| Charge-off rate, all loans | FRED `CORALACBS` | ↑ when rising |
| Commercial real-estate delinquencies | FRED `DRCRELEXFACBS` | ↑ when rising |
| Unrealised securities losses | FDIC Quarterly Banking Profile | ↑ when large and rising |
| Fed emergency lending usage (discount window) | FRED `WLCFLPCL` (verify) | ↑ on spikes |
| Regional vs large banks (KRE / XLF) | prices | ↑ when regionals break down |
| Bank CDS / bank bond spreads | paid / bond prices | ↑ when widening |
| Private-credit stress (BDC discounts to NAV, non-accruals) | BDC prices, filings | ↑ when rising |

**Utilities (`utilities`)**
| Indicator | Source | Effect |
|---|---|---|
| 10-year and real yields | FRED `DGS10`, `DFII10` | ↑ when rising fast |
| AI power-demand premium: utilities' relative run-up tied to data-centre deals | prices, filings | ↑ when AI theme cracks (spill-over) |
| Natural gas prices (fuel cost) | FRED `DHHNGSP` | ↑ when spiking (for gas-heavy utilities) |
| Rate-case outcomes and regulatory climate | state commission decisions | ↑ on adverse rulings |
| Wildfire and storm liability | event flags | ↑ on events |
| Relative valuation vs own history | prices, filings | ↑ at highs |

**Real estate / REITs (`reits`)**
| Indicator | Source | Effect |
|---|---|---|
| 10-year and real yields; cap-rate spread vs 10-year | FRED `DGS10`; Green Street / Nareit (paid/press) | ↑ when spread narrows |
| Commercial property prices | Green Street CPPI (paid) / Fed Z.1 | ↑ when falling |
| Office vacancy, CMBS delinquency | press (Trepp, brokers) | ↑ when rising |
| CRE lending standards (SLOOS) | Fed | ↑ when tightening |
| Bank CRE delinquencies | FRED `DRCRELEXFACBS` | ↑ when rising |
| Data-centre REIT exposure to AI capex | filings | ↑ when AI capex is cut |

**Homebuilders & housing (`homebuilders`)**
| Indicator | Source | Effect |
|---|---|---|
| 30-year mortgage rate | FRED `MORTGAGE30US` | ↑ when rising |
| Housing starts and permits | FRED `HOUST`, `PERMIT` | ↑ when falling off highs |
| New-home months' supply | FRED `MSACSR` | ↑ when rising (above ~7–8 months) |
| Builder sentiment | NAHB/Wells Fargo HMI | ↑ when falling |
| Mortgage purchase applications | MBA weekly (press) | ↑ when falling |
| Affordability | NAR index | ↑ when worsening |
| Lumber and building-material costs | FRED `WPU081` | ↑ when spiking |
| Cancellation rates, incentives | builder filings | ↑ when rising |
