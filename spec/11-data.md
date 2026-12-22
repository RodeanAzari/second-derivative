# Second Derivative spec: Data sources and pipeline

Part of the master plan in `CLAUDE.md`. Section numbers are global: "§9c" means section 9c wherever it lives (map in `docs/buildplan.md` §0).

## 11. Data sources and pipeline

### Free sources
| Source | Access | Notes |
|---|---|---|
| FRED / ALFRED | API key (`FRED_API_KEY`) | Use ALFRED `realtime_start` vintages for revised series |
| Fed EBP | https://www.federalreserve.gov/econres/notes/feds-notes/ebp_csv.csv | Monthly ~4th business day; history revises — store every download |
| Shiller data | shillerdata.com (ie_data.xls) | CAPE, prices, earnings, real rates from 1871 |
| FINRA margin statistics | FINRA website (xlsx) | ~3-week lag; NYSE series for pre-2010 history |
| CFTC Traders in Financial Futures | CFTC public reporting API (Socrata) | Weekly, Tuesday data released Friday |
| Ken French Data Library | CSV zips from the library's `ftp/` folder, read directly | Daily industry portfolios from 1926; momentum factor |
| CBOE | cboe.com historical CSVs | VIX, VIX9D, VIX3M, VIX6M, VIX1Y, VVIX, SKEW, the VXO archive, put/call (§20.9) |
| AAII | aaii.com sentiment xls | Weekly from 1987; check redistribution terms |
| NAAIM | naaim.org | Weekly |
| ICI | ici.org | Weekly fund flows, money market assets |
| SEC EDGAR | Form 4, 13F | Insider and hedge fund holdings |
| NY Fed | ACM term premium, household debt, recession probability | |
| Treasury | TIC data, auction results | |

| OECD Main Economic Indicators (via FRED) | FRED API | Monthly share prices, yields, short rates, CPI, unemployment for ~20–35 countries: the international samples of §10c.3 |
| SEC EDGAR submissions / `companyfacts` | public API (declare a User-Agent) | Filing-date-stamped company fundamentals for capex, cash flow and theme indicators |
| OCC | volume statistics | Option volumes |

### MVP data readiness (assessed 2026-11-10; step 3 of phase 1 confirms each from real downloads)
| Series | Free with full history? | Point-in-time? | Issue and action |
|---|---|---|---|
| S&P 500 and Nasdaq daily closes | prototype only: Yahoo `^GSPC` (1928), `^IXIC` (1971). Stooq has served a JavaScript bot check since at least 2026-11-15 and is not used. FRED `SP500` has 10 years | not revised | terms forbid commercial use: production vendor is §0 decision 3 |
| Treasury yields, fed funds, oil | yes (FRED) | not revised | — |
| CPI, claims, permits, payrolls, temp help | yes (FRED) | ALFRED vintages | use first-release values |
| Sahm rule | yes (`SAHMREALTIME`) | real-time version | — |
| Baa and Aaa yields | yes (FRED `BAA`, `AAA` monthly from 1919; `DBAA` daily from 1986) | not revised | Moody's series: read the FRED usage notes before any raw display |
| High-yield, CCC, BBB spreads | **no**: FRED rolling 3 years since April 2026 | — | §0 decision 2 |
| Excess bond premium | yes (Fed CSV) | **no**: whole history revises; store each download | `lookahead_risk: true` |
| NFCI | yes (FRED, from 1971) | **no**: re-estimated weekly; check which ALFRED vintages exist | `lookahead_risk: true` |
| Shiller CAPE, earnings | yes | earnings arrive late | apply a 4-month lag to earnings-based fields |
| Margin debt | NYSE member-firm series 1959-01 to 2017-11 from the Internet Archive copy of NYSE Facts and Figures (`files.NYSE_MARGIN_URL`), then FINRA (1997 on) scaled to the NYSE level in 2017-11 (ingested 2026-11-22) | ~3–4 week lag: stored as 55 days from the month's first day | NYSE notes the series is not strictly comparable before mid-1983 (Regulation T consolidated margin accounts in 1983–84) |
| VIX, VIX3M | yes (Cboe; FRED `VIXCLS`) | not revised | Cboe display terms |
| VIX9D, VIX6M, VIX1Y, VVIX, VXO | yes (Cboe) | not revised | start dates are not stated on Cboe's page: record them from the downloads. All but VXO begin after 2000, so they are comparison series, not training inputs (§20.4) |
| S&P 500 daily open, high, low | prototype: Yahoo | not revised | record where reliable values begin; inputs to the volatility models only, never the target (§20.2) |
| FOMC, CPI and payroll dates | yes (Federal Reserve, BLS) | scheduled dates only | `available_at` = the day the schedule was published (§20.9) |
| AAII survey | yes | not revised | redistribution terms unchecked: show percentile only |
| Ken French industries | yes | revised when the underlying database is updated (small); store each download | confirm commercial-use terms |
| NBER recession dates | yes | announced 4–21 months late | labels only, never features |

### Paid (ask owner first)
Survivorship-free constituent prices (e.g., Norgate) for breadth; NYSE up/down volume & points history (Lowry); FactSet earnings revisions; S3/Ortex short data; prime broker positioning; Bloomberg for cross-currency basis. From the §8.4 basket: option histories (OptionMetrics or Cboe DataShop), I/B/E/S, CRSP/Compustat, Baltic Exchange, CoinGlass, PitchBook, Similarweb, Trepp, Factiva/WSJ text, Conference Board survey history.

### Schedule
| Job | When | Pulls |
|---|---|---|
| Daily | weekdays ~6pm ET | prices (open, high, low, close), breadth, the Cboe volatility indices, put/call, spreads, yields, MOVE, dollar, copper/gold, GVIP, sector ETFs |
| Weekly | Thu/Fri | claims, NFCI, COT, AAII, NAAIM, ICI, Fed balance sheet |
| Monthly | on release | CPI, payrolls/Sahm, ISM, FINRA margin, LEI, retail sales, permits, TIC, UMich, EBP |
| Quarterly | on release | SLOOS, 13F, Z.1, buybacks, NY Fed household debt |

Every job: idempotent, retries, source health check, alert on stale data beyond normal lag.

Built 2026-11-26 (`ingest/schedule.py`, `docs/operations.md`): `sd jobs run daily` (weekdays 18:30 ET) and `sd jobs run weekly` (Saturdays 10:00 ET) on the owner's machine. Monthly and quarterly sources are picked up by the weekly job. The health age limit follows each dataset's `releases` (how often the source publishes).

**Note for sandboxed Claude sessions:** some cloud sandboxes block outbound requests to FRED and other sites. If network access fails, write the ingestion code and have it run on the owner's machine or in GitHub Actions; do not try to work around a blocked network.
