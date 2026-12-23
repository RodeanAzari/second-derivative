# Unusual free data with long pre-2000 history

Checked 2026-12-22 against `indicator_registry.csv` and `spec/11-data.md`. Only coverage dates, titles and terms were read; no series was compared with market outcomes.

**How to read it.** V = I opened the file or API and saw these dates. L = dates come from the NBER Macrohistory index only. FRED ids open at `https://fred.stlouisfed.org/graph/fredgraph.csv?id=ID`. Licence: PD = FRED tag "public domain, citation requested"; C = "copyrighted, citation required" (the NBER series I checked; settle before any public display). "Memory" = not confirmed by a source here. Publication lags are from memory unless linked; ALFRED vintage depth was not checked for any series.

**Main finding.** Few sources have both a pre-1950 start and a live feed. Ranks 1-9 do, though several need a splice. Ranks 10-22 mostly add training or replication years, or have a gap.

## Ranked candidates

| # | Source and id | Coverage, frequency | Live? | Lag / revision risk | Licence | Mechanism | Tested in research? |
|---|---|---|---|---|---|---|---|
| 1 | Bank borrowing from the Fed: `M14067USM144NNBR` (bills discounted) + `BORROW` | V 1915-01 to 1969-10; 1959-01 to 2026-11, monthly | Yes | Days to weeks; low | C / PD | Banks short of reserves: tight money, then stress | No forecasting test found. Meaning changed with operating procedures and the 2008/2020 facilities; scale by bank reserves |
| 2 | [Livingston Survey](https://philadelphiafed.org/surveys-and-data/real-time-data-research/livingston-historical-data): medians, individual replies, dispersion; S&P forecasts included | V 1946-06 to 2026-12, twice a year (many variables start later) | Yes | Published June/December; replies are not revised | Terms not checked | Economists' expected growth and disagreement | Not checked. The old stock-price file (1952-90) is flagged as possibly containing errors |
| 3 | Historical newspaper policy uncertainty: `USEPUNEWSINDXM` | V 1900-01 to 2026-11, monthly | Yes | Rescaling can revise history: store each download | PD | Uncertainty delays hiring and investment | Widely used. **Upgrade:** registry `epu_index` has no start date |
| 4 | Factory workweek: `M0829BUSM065NNBR` + `AWHMAN` | V 1932-01 to 1969-04; 1939-01 to 2026-11, monthly (L from 1920) | Yes | About 1 week; revised, use vintages | C / PD | Firms cut hours before jobs | Yes: [average lead about 4 months](https://www.nber.org/system/files/chapters/c2544/c2544.pdf) in a 1959 study; [weak before 2008](https://www.bls.gov/opub/mlr/2011/04/art10full.pdf). Registry has overtime only |
| 5 | Industrial commodity prices: `WPU101` iron and steel, `WPU102` nonferrous, `WPU012` grains; `WPU091503` boxes | V 1926-01 to 2026-11 (boxes 1947-01), monthly | Yes | 2-3 weeks; short revision window | PD | Demand for materials and packaging turns early; sector input costs | Not checked for these ids. Registry copper starts 1960 |
| 6 | Bank failures: `M09036USM155NNBR` + [FDIC API](https://api.fdic.gov/banks/failures) | V 1921-01 to 1933-02 monthly; 1934-04 to 2026-11 by event | Yes | Days; low | C / US government | Bank stress cuts credit; financials sector | [Failing Banks](https://arxiv.org/abs/2506.06082) covers 1863-2024 at bank level. Suspensions are not failures; long runs of zeros |
| 7 | Firm counts by industry in [Ken French's files](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | V 1926-07 to 2026-10, monthly | Yes | About 1-2 months; CRSP history can revise | Copyright; conditional permission | Net listings by sector: issuance booms, delisting waves | Not checked. Returns are already used; counts are not. Exchange additions (1962, 1973) create jumps (memory) |
| 8 | Fed discount rate: `M13009USM156NNBR` + `INTDSRUSM193N` + `DPCREDIT` | V 1914-11 to 1969-07; 1950 to 2021-08; 2003-01 to 2026-12 | Yes | Same day; none | C / not checked | Count of consecutive rises or cuts gives a policy cycle back to 1914 | Old market rule; no test found. Regime changed in 2003 (memory) |
| 9 | Electric and gas utility output: `IPUTIL` / `IPG2211A2N` | V 1939-01 to 2026-11, monthly | Yes | About 2 weeks; revised, use vintages | PD | Physical activity proxy | **Upgrade:** registry `electricity_usage` starts 1955 (verify). Includes gas; weather noise |
| 10 | Federal receipts: `M1504AUSM144NNBR`, `M1504CUSM144NNBR`, `MTSR133FMS`; quarterly `W006RC1Q027SBEA` | V 1879-1933; 1939-62; 1980-10 to 2026-11, monthly; quarterly 1947 to 2026-Q3 | Yes | About 2 weeks monthly; the quarterly series revises | C / not checked | Receipts follow wages and profits | Not checked. Monthly gap 1962-80; [scans](https://fiscal.treasury.gov/accounting/monthly-treasury-statement/previous) exist. Tax-law changes distort it |
| 11 | Broker margin receivables: `BOGZ1FL663067003Q` | V 1945-Q4 to 2026-Q3, quarterly | Yes | About 10 weeks; revised | PD | Leverage before declines | **Upgrade:** extends `margin_surge` (1959) back 14 years |
| 12 | Commercial and industrial loans: `BUSLOANS` | V 1947-01 to 2026-11, monthly | Yes | Weeks; benchmark revisions | Not checked | Late-cycle inventory borrowing, then contraction | Usually treated as lagging (memory): use acceleration, not level |
| 13 | [Treasury auctions API](https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/od/auctions_query): high minus average yield | V first rows 1979-10; bid-to-cover from 1994-09, by auction | Yes | Same day; none | US government | Weak demand signals strained dealers | No test found. **Upgrade** to `auction_tails`: the 1979 fields give 20 pre-2000 years |
| 14 | [Patent values (KPSS)](https://github.com/KPSS2017/Technological-Innovation-Resource-Allocation-and-Growth-Extended-Data) | V (readme) 1926 to 2025, dated by patent | Yearly file only | 9+ months; citations look ahead, do not use | None stated: ask | Innovation booms precede run-ups and displacement | [Growth and reallocation](https://academic.oup.com/qje/article/132/2/665/3076284), not declines |
| 15 | [American Stories](https://huggingface.co/datasets/dell-research-harvard/AmericanStories) newspaper text | Licence V; coverage to the early 1960s (memory) | No | Text fixed; choose words without hindsight | CC BY 4.0 | Build our own fear and sentiment index | Similar: [170-year sentiment](https://www.nber.org/papers/w32026), [NVIX](https://asafmanela.github.io/data/). `sf_news_sentiment` starts 1980, so a gap remains |
| 16 | Business failures: `M0929CUSM474NNBR` (count); `M0933AUSM144NNBR`, `M0933CUSM144NNBR` (liabilities) | V 1939-65; 1894-1938 and 1939-68, monthly | Partly: [US Courts](https://uscourts.gov/data-news/reports/statistical-reports/bankruptcy-filings-statistics), quarterly, online from 2007 | Live lag weeks; low | C | Failures rise as credit tightens; peaks near bottoms | Not checked. Gap from 1968 to live data |
| 17 | NYSE share volume: `M11002USM444NNBR` | V 1875-01 to 1966-08, monthly | Needs another live source | None | C | Volume booms and drying-up | Extends `turnover_skew` backwards |
| 18 | Money-market stress: call `M13001USM156NNBR`, 90-day time `M13003US35620M156NNBR`, commercial paper `M13002US35620M156NNBR` | V 1857-1970; 1890-1956; 1857-1971, monthly | No (nearest: `paper_bill_spread`) | None | C | Call-rate spikes show funding panics | [Paper-bill spread widens before recessions](https://nber.org/system/files/working_papers/w3879/w3879.pdf); no call-rate test found |
| 19 | Bank clearings and debits outside New York: `M12014USM144NNBR`, `M1216BUSM027NNBR` | V 1875-01 to 1964-02; 1943-64, monthly | No | None | C | Closest thing to monthly spending before GDP | Not checked. Best use: replication before 1950 |
| 20 | Freight cars loaded: `M03002USM544NNBR` + `RAILFRTCARLOADSD11` | V 1918-01 to 1973-12; 2000-01 to 2026-09, monthly | Yes | About 2 months | C / PD | Goods shipments; industrials | Not checked. The 1974-99 gap covers most of the discovery period |
| 21 | Help-wanted ads: `M0882AUSM349NNBR` + [Barnichon file](https://www.frbsf.org/wp-content/uploads/sites/4/HWI_index.txt) | V 1919-01 to 1960-08; 1951-01 to 2014-12, monthly | Via JOLTS | File frozen in 2014 | C / free for research with citation | Vacancies fall before layoffs | **Upgrade:** extends `vu_ratio_off_peak` (1951) to 1919 |
| 22 | US births, shifted back to conception | [Monthly tables from the 1930s](https://www.nber.org/research/data/us-vital-statistics-births-1931-1968) are page images; not opened | [Yes](https://cdc.gov/nchs/nvss/vsrr/provisional-tables.htm), provisional | Months, plus nine for conception | US government | Couples react to expected income | [Conceptions fell several quarters before recent recessions](https://www.nber.org/papers/w24355). Too late to use live, needs transcription |

## What to do first

1. **Free upgrades to existing ids:** 3, 9, 11, 13 and 21. They add years without adding hypotheses.
2. **New live indicators:** 1, 4, 2 and 6. Fix signs and splice rules in `spec/decisions.md` before looking at results.
3. **A pre-1950 replication panel** from 16-19 plus the early halves of 1, 4 and 8. It can test a mechanism on extra recessions, but cannot feed a live score.
4. **Most ambitious:** 15. A word list fixed in advance, run on public newspapers, would avoid NVIX's non-commercial terms.

**Splice rule:** compare growth rates or ranks within each segment, never levels across a join.

## Unverified leads

- **Monthly corporate bond curves, 1860-2024** ([paper](https://jepayne.github.io/files/LPSS_HistoricalSpreads.pdf)): potentially the best long credit series; no download found.
- **Bank equity returns, 46 countries, 1870-2016** ([paper](https://www.nber.org/papers/w26908)): no download found; held-out countries must be removed first.
- **Causes of daily market jumps since 1900** ([site](https://www.stockmarketjumps.com/data)): the page links a sheet and a zip; I could not export the sheet. Hand-coded, so probably no live feed.
- **UK macro data** ([Bank of England](https://www.bankofengland.co.uk/-/media/boe/files/statistics/research-datasets/a-millennium-of-macroeconomic-data-for-the-uk.xlsx)): file exists, dated 2024-09; not opened. The UK is not held out.
- **FOMC minutes from 1936** ([Fed archive](https://www.federalreserve.gov/monetarypolicy/fomc_historical.htm)): documents, not a dataset. Old transcripts appear years later, so date them by release.
- **New corporate issues, 1919-57** (NBER `m10007`): L only; my guessed FRED id failed.

## Checked and rejected

| Source | Why |
|---|---|
| NVIX | Already in the registry; ends 2016-03, non-commercial |
| Google Books finance sentiment (Manela) | Annual, ends 2009, eight countries, non-commercial |
| Long-run corporate default rates (1866-2008) | No download found; the authors find stock returns predict defaults, not the reverse |
| Macrohistory.net (JST) | Annual; terms bar commercial data providers; includes held-out countries |
| Work stoppages (BLS) | Annual from 1947, monthly detail from 1993; coverage rule changed in 1982 |
| El Niño ([NOAA](https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt), live from 1950) | Evidence found was mostly student theses with mixed results; at most a food or energy sector control |
| Vehicle miles (`TRFVOLUSM227NFWA`) | Starts 1970; no recession evidence found |
| Currency in circulation (`CURRCIR`) | Starts 1917 but discontinued 2025-10 |
| Postal receipts (`M15006USM144NNBR`) | Ends 1942, no live version checked |
| GDELT, Wikipedia, Google Trends | Too short for pre-2000 training (from memory) |

**Not researched:** NYSE seat prices, monthly dividend cuts, mortality, migration, Michigan microdata. A search of the NBER index found no brokers' loan series under that name.
