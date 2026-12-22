# Second Derivative spec: what it is, and the framework behind it

Part of the master plan in `CLAUDE.md`. Section numbers are global (map in `docs/buildplan.md` §0). Holds §1 and §3.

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

## 3. Background framework (why the design looks like this)

- **Dalio's debt cycle** is the skeleton: expansion → late-cycle top → decline → bottom/recovery. Dalio's bubble gauge asks six questions: prices high vs traditional measures; prices discounting unsustainable conditions; many new buyers; broad bullishness; purchases financed by leverage; extended forward purchases (capex, inventory). Tops come when tightening meets leverage and high prices ("the more leverage and higher the prices, the less tightening it takes to prick the bubble").
- **Vulnerability vs trigger:** valuation/leverage/positioning say the market is fragile; tightening, credit widening and breadth breakdown say it's being tested. Correction Risk needs both.
- **Recession risk ≠ correction risk.** 1987, 1998, 2022 and 2025 were sharp declines without recessions; 2020 was a recession with almost no warning. Keep the scores separate.
- **Credit leads stocks.** In all 8 major S&P declines since 1997, HY spreads began widening from their low before the equity peak (median lead ~7 months, range 1–13).
- **Most published predictors fail out of sample** (Goyal & Welch 2008). Sign restrictions and forecast combination help modestly (Campbell & Thompson 2008). Design for honesty, not impressiveness.
- **Volatility is the benchmark to beat.** The chance of a 10% drop within a year is mechanically higher when volatility is high, so a model that only repackages volatility adds nothing. Every warning score must beat the volatility-only estimate (§10 baselines).
