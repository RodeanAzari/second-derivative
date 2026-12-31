# Second Derivative spec: Analog engine

Part of the master plan in `CLAUDE.md`. Section numbers are global: "§9c" means section 9c wherever it lives (map in `docs/buildplan.md` §0).

## 9. Analog engine

### Event library (built automatically from prices — never hand-picked)
- Detect every peak-to-trough decline ≥5% in S&P 500 closes since 1950 (also run on Nasdaq Composite, MSCI World, KOSPI). Primary definition: an episode starts at a running high, includes the lowest close before price recovers to that high. Also record internal swings for long bear markets: the down legs of a zigzag that turns on a 10% move in closes (owner decision 2026-11-18; a 5% zigzag split 2008 into eleven legs and cut 2010 and 2011 short).
- **Tiers:** pullback 5–10% (~40 since 1950), correction 10–20% (~25), bear 20%+ (~14). Yardeni counts ~40 10%+ declines since 1950; ~60 5%+ pullbacks from all-time highs.
- **Near misses:** periods where CRS ≥ warning level for 13+ weeks with no 10% decline in the next 12 months (e.g., 1996–97, 2023–24). Generated after scores exist.
- **Episode record:** peak/trough/recovery dates, depth, duration, recession flag, trigger tags (rate shock, credit, oil price spike, theme bubble, exogenous shock, policy), and weekly history of all 4 scores + 12 category scores from 104 weeks before peak to 52 weeks after trough.
- **Pre-1970 extension:** 1929, 1937, 1962, 1966, 1969 etc. with reduced indicator set: prices/breadth, Treasury yields, Baa−Aaa spread (FRED from 1919), CAPE, unemployment, NYSE margin debt where available.

### Matching (against every week of every episode, before AND after the peak)
1. **Snapshot match:** vector of 12 category sub-scores (+ a few key raw indicators e.g., HY spread change, curve). Mahalanobis distance on percentile-normalized values → similarity 0–100. Best-matching week = **clock position**.
2. **Trendline match:** last 26 and 52 weeks of the 4 score paths vs each episode via DTW with a Sakoe-Chiba band limiting time warp to ±25%. Output aligned position + **speed ratio**.
3. **Combined similarity:** weighted blend (blend set on training). Exclude below a minimum similarity; if none qualify, output "no close historical match".

### Forecast
**Owner decision 2026-12-01: shown as history, not as a forecast.** The phase-3 gate failed on skill (`reports/phase3_gate.md`): the similarity-weighted matches forecast worse than every past episode week weighted equally. The matches and what followed each one are still shown, labelled "no forecast skill", always beside that equal-weight benchmark; the ranges and chances below are computed and shown as "what followed these past weeks", never as a prediction (`spec/decisions.md` 2026-12-01).
- Top 5–10 matches above minimum, similarity-weighted.
- From each clock position read: weeks to peak (if pre-peak), weeks to trough, further decline, weeks to recovery; adjust by speed ratio.
- Output weighted median, 50% and 80% ranges; P(further −10% / −20% within 6 and 12 months); share of near-miss matches.
- Quality gauges: **match quality** (best similarity vs typical) and **agreement** (dispersion of outcomes). Grey out low-quality/low-agreement forecasts.
- **Decline type:** the similarity-weighted share of the top matches by trigger tag (theme bubble, credit, rate shock, recession, exogenous shock, policy), shown as "if a decline comes, what kind". Display only; graded on whether the leading tag matched the type of the episode that followed.

### Difference report
For each top match, list categories/indicators with largest gaps vs today at the aligned week (percentile points, direction).

### Guardrails
Always show ≥3 matches with similarity; never a single analog overlay; show near-miss share and spread; never extend an analog past its episode end; log every live forecast.

**See also §19.1 and §19.5** (`spec/19-product-features.md`): the time machine and the public page for each past decline are generated from the event library and the walk-forward outputs.
