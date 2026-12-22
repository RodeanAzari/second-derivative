# Second Derivative spec: Portfolio Risk

Part of the master plan in `CLAUDE.md`. Section numbers are global: "§9c" means section 9c wherever it lives (map in `docs/buildplan.md` §0).

## 9c. Portfolio Risk (core feature)

**What it does (owner's spec, 2026-11-08; a core part of the product, originally planned as an extension):** the user connects a portfolio (e.g., Interactive Brokers through its official AI connector) or imports one. The Portfolio Risk page then shows:
1. **Expected drawdown** of the whole portfolio over the next **1 month, 3 months, 6 months and 1 year**, as a distribution (typical and bad-case), not a single number. No 2-year or 5-year outputs (owner decision 2026-11-08): nothing in the system has proven skill beyond about 12 months.
2. **Leverage and margin in use**, and the **risk of forced liquidation** (how big a move triggers it, and its probability by horizon).
3. **How each holding moves relative to the market and to its own sector** (stocks, ETFs, bonds, crypto, options, futures, cash/FX), and how that drives the portfolio's risk.

**Read this first — regulation.** This page is personalized: it analyzes one person's account. The rest of the product is general information (the same for every reader), which is what the usual exemptions from adviser registration rely on: in Canada, NI 31-103 s. 8.25 exempts advice that "does not purport to be tailored to the needs of the person" receiving it (s. 8.25(5): the section does not apply in Ontario, which deals with this in its own Securities Act); in the US, the publisher's exclusion (Lowe v. SEC, 1985) covers impersonal, regularly published content. A portfolio-specific risk analysis may not fit either. Therefore:
- **Get a securities lawyer's written opinion before building this module** (not only before release), because the answer can change the design: e.g., present it as a self-directed calculator the user runs on their own data, process data only in the user's browser, partner with a registered firm, or register.
- Build it as a **separable module behind a feature flag**, so the general product can launch even if this page must change or wait.
- Design it as **risk information only**: it may say "a 14% Nasdaq decline would put this account below maintenance" or "in 1 in 10 simulated paths the portfolio falls 28% within a year", but it must never say "sell X", size positions, suggest an "optimal" portfolio, or generate orders.

**Timing:** built in phase 3c (§13), after the sector scores and analog engine, which it reuses. Design reference: `design/Portfolio.dc.html`.

### Data access
- **IBKR's official AI connector.** Interactive Brokers offers certified connectors for Claude and other assistants, and a remote MCP server (`https://api.ibkr.com/v1/api/mcp-public`) usable from Claude Code and other MCP clients. Authentication happens on IBKR's own screen; credentials are not shared with the AI app; access is per account and revocable in Client Portal > Settings > Manage Third-Party Consents. The connector exposes positions, balances, trade history, margin and market data; trade instructions go to an "AI Instructions" tab and require manual approval. Verify current tool names and fields against IBKR's documentation at build time.
- **CSV / manual import** for every other broker (e.g., Questrade, Wealthsimple, other Canadian and US brokers): ticker, quantity, price, currency, account type, margin loan balance, and for bonds coupon/maturity. No credentials involved. Margin thresholds for imported accounts use the broker's published rules where known, otherwise Reg T / IIROC-CIRO style defaults clearly labelled as assumptions.
- **Hard rules:**
  - Read-only. **Never** call any order, instruction or trade tool, even if asked.
  - Never store broker credentials or tokens in the repo; follow the connector's OAuth flow.
  - Store the minimum account data needed, encrypted at rest, deletable by the user on request. Treat it as personal financial information (Canada: PIPEDA; get privacy advice before multi-user release).
  - Abstract behind a `BrokerAdapter` interface (`get_positions`, `get_balances`, `get_margin`, `get_option_chain`) with `IbkrAdapter` and `CsvAdapter` implementations.

### Inputs per account
Positions (stocks, ETFs, bonds and bond ETFs, crypto, options, futures, short positions, cash), quantities, prices, currency (CAD/USD and others); net liquidation value; equity with loan value; loan/cash balance; initial and maintenance margin requirement; excess liquidity; margin type (Reg T, portfolio margin, Canadian margin); for bonds: coupon, maturity, rating, duration; for options: strike, expiry, type.

### Mapping each holding to risk factors
| Asset | Factors | Notes |
|---|---|---|
| Stocks | market (S&P 500, or TSX for Canadian listings), own sector excess return (sector − market, §9b sectors), idiosyncratic | sector from classification; idiosyncratic tails Student-t |
| ETFs | look-through to holdings (issuer holdings files, free) → market, sector, bond and FX factors | leveraged/inverse ETFs: daily-reset path simulation |
| Bonds, bond ETFs | interest-rate change × duration and convexity; credit-spread change × spread duration; default/jump for HY | rates and credit factors come from the market layer (yields, HY/IG spreads) |
| Crypto | crypto market factor (BTC), equity-market beta (time-varying; higher since 2020), idiosyncratic | trades 24/7 (liquidation can happen on weekends); short history (liquid data from ~2013); very fat tails |
| Options | full revaluation (Black-Scholes or broker greeks) with implied volatility rising as markets fall (historical VIX-vs-S&P relationship) | |
| Futures | notional exposure to the underlying factor | |
| Cash and FX | currency factor (e.g., USD/CAD) | for a CAD-based investor the USD often rises in global selloffs, partly cushioning losses; model it, don't assume it |

### Relative-movement analysis (per holding)
Computed from daily and weekly history (≥3 years where available; sector proxy history for earlier episodes):
- Beta to the market and beta to its sector's excess return; idiosyncratic volatility; Bayesian shrinkage of betas toward the sector average (short histories are noisy).
- **Downside beta** (market down weeks), **crisis beta** (during past ≥10% market declines and during its own sector's declines), correlations in normal vs stress regimes.
- **Upside / downside capture ratios** vs the market and vs its sector.
- Its actual drawdown in every event-library episode it existed for.
- Plain-language summary per holding: "fell about 1.8× as much as the market and 1.2× as much as semiconductors in past selloffs".

Factor model used for simulation, for holding *i*:
r_i = α_i + β_i,m·r_m + β_i,s·(r_s − r_m) + β_i,rate·Δy + β_i,cr·Δspread + β_i,c·r_crypto + β_i,fx·Δfx + ε_i, with separate normal-state and stress-state betas and Student-t residuals.

### Drawdown forecast method
1. **Scenario paths (daily).** Filtered historical simulation: stationary block bootstrap of historical factor returns, rescaled to current volatility (EWMA/GARCH filter), and **conditioned on today's state**: historical blocks are reweighted by (a) analog similarity to today (§9) and (b) importance weights so that simulated 12-month P(S&P −10%) and P(S&P −20%) match today's Correction Risk and Bear Risk, and sector paths match sector Correction Risk, and (c) the current stock–bond regime: bonds cushioned stocks in 2008 and 2020 and fell with them in 2022, so blocks are weighted toward periods whose rolling 12-month stock–bond correlation and inflation level resemble today's. ≥10,000 paths, fixed seeds, Monte Carlo error reported.
2. **Portfolio revaluation along each path:** factor model + idiosyncratic draws, option revaluation, leverage and margin interest, daily margin check with an intraday-excursion adjustment (worst intraday move is larger than the close-to-close move; calibrate the ratio from history).
3. **Outputs per horizon:** distribution of portfolio **maximum drawdown** (median, 75th, 90th, 95th percentiles), P(max drawdown ≥ 10% / 20% / 30% / 50%), conditional drawdown-at-risk (average of the worst 5%), and the end-of-horizon return distribution.
4. **Horizons.** 1m, 3m, 6m and 1y only, all **conditional** on today's scores, sector scores and analogs. No 2y/5y outputs.

### Leverage and liquidation
- **Leverage metrics:** gross and net leverage, margin utilisation (maintenance requirement ÷ equity), cushion (excess liquidity ÷ net liquidation value), and "distance to liquidation in units of typical daily volatility".
- **Margin model:** calibrate so that at 0% shock the model reproduces the maintenance requirement the broker reports; recompute at shocked prices (Reg T percentages, portfolio-margin scenario ranges or Canadian rules); add a **house-margin stress** (brokers can raise requirements at their discretion in volatile markets; IBKR's agreement allows it at any time), e.g., +50% on concentrated or volatile names. Key quantity: **excess liquidity = equity with loan value − maintenance requirement**.
- **Thresholds (root-finding):** S&P and Nasdaq moves at which excess liquidity reaches 10% of requirement (IBKR warning zone) and 0 (liquidation); single-stock move for each large position; combined market + top-holding scenario.
- **Liquidation probability** by horizon (1m … 1y) from the simulated paths, under normal and house-stress margin. IBKR liquidates in real time when an account is in deficit, with market orders and typically without a traditional margin call, so intraday breaches count. Crypto trades 24/7; check whether the broker allows crypto on margin (often not at IBKR — verify) and model weekend gaps.
- **Historical stress replay:** apply the actual daily path of each past episode in the event library (1987, 2000–02, 2008, 2020, 2022, 2025 and the closest analog matches) to today's portfolio; report breach yes/no, day of breach and worst excess liquidity.

### Outputs (screen)
- **Summary:** net liquidation value, leverage, margin cushion, one plain sentence ("In a typical year this portfolio's worst drop is about 14%; in a bad year (1 in 10) about 31%. A 22% Nasdaq fall would trigger liquidation.").
- **Drawdown outlook:** four horizons (1m, 3m, 6m, 1y) with median and 90th/95th-percentile worst drawdown, P(≥20%), and a confidence label per horizon.
- **Liquidation panel:** market moves to warning and liquidation (normal and house-stress), liquidation probability by horizon.
- **Holdings table:** asset class, weight, sector, beta to market, beta to sector, downside/crisis beta, down-capture vs market and vs sector, **share of portfolio risk** (Euler allocation of conditional drawdown-at-risk), single-name move to liquidation.
- **Risk breakdown:** by asset class, sector and factor (market, sector, rates, credit, crypto, FX, idiosyncratic); concentration (top-5 weight, Herfindahl index).
- **Stress replay table.**
- **"How accurate is this?" panel** with the §10b scorecard for these outputs. Beside every drawdown forecast, how often its 1-in-10 figure was exceeded before 2000, per horizon, and where that is above 10% the words "bad cases may be understated" (owner, 2026-12-09: the phase-3c-i gate passed, but all-stock portfolios were exceeded 12-16% of the time).
- Always: "Information only. Not investment advice. Broker margin rules can change without notice; your broker's own figures are authoritative."

### Validation (§10b applies in full)
- Margin model error at 0% shock and for small moves vs the broker's reported numbers (must be within a set tolerance before showing thresholds).
- **Synthetic-portfolio backtest:** thousands of portfolios sampled from real historical holdings (stocks, ETFs, bonds, crypto where it existed; leverage 1.0–2.0×), started monthly from 2000 to 2026 using only data available at the time. Check coverage of the drawdown quantiles (the 90th-percentile drawdown should be exceeded about 10% of the time) with Kupiec and Christoffersen tests, pinball loss vs simple benchmarks (volatility scaling; beta × index scenario), and calibration (Brier, reliability) of liquidation probabilities on reconstructed margin accounts. Timing: anything that needs the scores for 2000–2026 runs in phase 4 with the single holdout opening (§2 rule 3); the phase 3c gate uses the unconditioned engine on any period and the conditioned engine on pre-2000 portfolios of industry and bond returns.

### Build estimate
About 6–7 weeks (phase 3c): adapters and CSV import (1), asset mapping, ETF look-through and relative-movement analysis (2), scenario engine and revaluation (2), margin and liquidation (1), screen and validation (1).

**See also §19.3** (`spec/19-product-features.md`): the fixed model portfolios use this engine with no broker connection and no personal data (phase 3c-i). Everything in this file that touches a broker or a person's positions is phase 3c-ii: built for the owner's own portfolio and private use without the legal opinion (owner, 2026-12-08); it keeps its legal gate for anyone else.

**See also §20.8** (`spec/20-volatility.md`): for S&P 500 option positions a member already holds, the page shows the chance each strike is touched before expiry, from the model and as priced by options, with the change this week. Phase 3c-ii: the owner's private use only until the legal opinion, and never with a suggestion attached.
