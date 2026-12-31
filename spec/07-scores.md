# Second Derivative spec: Scores: categories, weights, calibration, read-outs, regime

Part of the master plan in `CLAUDE.md`. Section numbers are global: "§9c" means section 9c wherever it lives (map in `docs/buildplan.md` §0).

## 7. Categories and starting weights

Average indicators within a category first (available indicators only; equal weight among those with training grade A or B, half weight for C, zero for U, §10b.6), then combine categories. Weights (%) are priors; calibration may adjust within ±50% of each prior, never flip sign, never zero out a category.

| Category (id) | Role | Correction Risk | Recession Risk | Bottoming | Rebound |
|---|---|---|---|---|---|
| Credit and financial conditions (`credit`) | trigger | 15 | 15 | 10 | 15 |
| Liquidity, funding and the dollar (`liquidity`) | trigger | 5 | 5 | 5 | 5 |
| Monetary policy, rates, inflation, energy (`monetary`) | trigger | 15 | 10 | 0 | 5 |
| Valuation and capex (`valuation`) | vulnerability | 12 | 0 | 0 | 0 |
| Earnings (`earnings`) | trigger | 8 | 5 | 0 | 5 |
| Leverage, positioning and flows (`leverage`) | vulnerability | 15 | 0 | 10 | 15 |
| Breadth and trend (`breadth`) | trigger | 12 | 0 | 25 | 35 |
| Sentiment, volatility and options (`sentiment`) | vulnerability | 8 | 0 | 40 | 0 |
| Theme stress, AI (`theme`) | vulnerability | 10 | 0 | 0 | 0 |
| Macro and labor (`macro`) | trigger | 0 | 50 | 0 | 10 |
| Consumer and global stress (`consumer_global`) | trigger | 0 | 15 | 0 | 0 |
| Insiders (`insiders`) | confirmation | 0 | 0 | 10 | 10 |

Twelve categories (changed 2026-11-10: liquidity and earnings were folded into credit and valuation in the weights table while the dashboard design already showed them as their own rows; they are now separate everywhere, and each column still sums to 100). Bear Risk uses the Correction Risk weights. Research-paper indicators (§8.3) and candidates (§8.4) are assigned to one of the twelve at pre-registration. "Role" drives the fragile-or-triggered read-out below; an indicator can override its category's role in its YAML.

### Calibration
- Raw composite = weighted average of category scores (0–100).
- Convert to probability with a logistic regression fit on the training period against the score's label (§10). Report the calibration curve.
- Scores with too few training events (Bottoming/Rebound) may use isotonic calibration or report a percentile instead of a probability — document the choice.
- **Correction and Bear Risk use percentile display (owner, 2026-11-21; §13 kill criteria):** no indicator passed its tier hurdle, so nothing is calibrated. The composite of every tested indicator (`config/scores.yaml`), equal weight inside a category whatever its grade, §7 prior weights, is shown as its expanding percentile of its own published history from 260 published weeks on, never as a probability. Bear Risk shows the same rank and its base rate. Built in `scores/composite.py`; `reports/composite_v1.md`.
- **Recession Risk (owner, 2026-12-29; replaces the entry below for this score):** shown as the chance from the yield curve alone (`backtest/recession.py` `shown`), refitted each January on weeks at least 33 months old; the fit of January 2000 stays in force. The composite below still feeds the analog matching, as "Recession conditions". If the chance misses in the holdout, its page stops showing it and shows the curve and its history only (owner, 2026-12-30).
- **Recession Risk, Bottoming and Rebound (owner, 2026-11-25):** each is displayed as the same kind of percentile composite (every indicator tested for it in `reports/scorecards_v2.md` whose category has a weight for it, grade ignored, §7 priors, nothing fitted; `config/scores.yaml`). A score may be shown as a probability only if its §7 grade-weighted version (members graded A or B) reaches the 50% coverage floor (§5) and beats the base rate and the score's simple baseline (Recession: the yield curve; Bottoming: the S&P 500's drawdown from its 52-week high; Rebound: the S&P 500 against its 200-day average) on log loss in the pre-2000 walk-forward (one-sided Diebold-Mariano p < 0.10 each). `uv run sd scores`; `reports/scores_v1.md`.

### Trend metrics (every score)
- Level smoothed with a 5-day mean (daily scores) or 4-week mean (weekly).
- Δ4w, Δ13w; 13-week OLS slope (points/week); acceleration = slope now − slope 13 weeks ago.
- Streak: consecutive weeks up/down.
- Percentile vs all history, and vs the 12 months before each past top.

### Score read-outs (computed for every score, stored weekly, shown on the score page)
- **Normal level:** the score's base rate.
- **Uncertainty band:** 80% band from the block bootstrap of the calibration fit (§10c M1), shown as "64 (57–70)".
- **Coverage:** share of inputs present and fresh (§5 conventions).
- **Why it moved:** the composite is a weighted average, so its change over any window splits exactly into category contributions (weight × change in category score) and, inside a category, indicator contributions. On the probability scale, contributions are rescaled to sum to the change in the published score. Show the top movers up and down.
- **Fragile or triggered** (Correction and Bear Risk): two sub-scores, the weighted averages of the vulnerability categories and of the trigger categories, each as a percentile of its own history. Four states with one cut-off at the 70th percentile: calm (both below), fragile (only vulnerability at or above), triggered (only trigger at or above), fragile and triggered (both). Display only; the cut-offs are placeholders frozen with the regime thresholds, and the combination is tested as the candidate `meta_vuln_x_trigger`.
- **Risk by horizon:** the same composite calibrated to the 1-, 3-, 6- and 12-month labels, constrained so the probability never falls as the horizon lengthens, each with its own normal level and its own Accuracy Score. A horizon graded below C is greyed out with "no proven skill at this horizon". Twelve months stays the headline.
- **Market drawdown outlook:** the §9c scenario engine run on the S&P 500 itself (and on each sector): median, 1-in-4 and 1-in-10 worst drop over 12 months, next to the same figures in normal conditions. Built with the engine in phase 3c; graded as a distribution forecast (§10c.8).
- **Model versus volatility:** the score next to the volatility-only estimate (`vol_touch_prob`), so a user sees what the model adds.
- **Decline type:** from the analog engine (§9).
- **Under percentile display (2026-11-26):** the uncertainty band, risk by horizon and model versus volatility need a calibrated probability and are not built; the volatility-only estimate is shown on its own. Built in `scores/trend.py` and `scores/readout.py`; `uv run sd readouts`; `reports/readouts_v1.md`.

### Regime state machine (`regime.yaml`; thresholds are placeholders until frozen; use hysteresis)
Correction Risk's normal level is near 50, so when the thresholds are frozen express them relative to each score's normal level (for example "CRS at least 10 points above normal and rising"), not as the absolute numbers in this placeholder table.

**Frozen 2026-11-26 (owner; `config/regime.yaml`, `spec/decisions.md`):** the table below as written, relative to a normal level of 50 (every score is in percentile display), nothing searched. Trend break = S&P 500 below its 200-day average 2 weeks running; confirmed by credit or breadth = that category of the Correction Risk composite at or above its own 70th percentile; "normal 13 weeks" = both below it 13 weeks running; "rising" = 13-week slope > 0. Built in `scores/regime.py`; `uv run sd regime`; `reports/regime_v1.md`. **Hidden (owner, 2026-11-26):** no skill before 2000 (concordance 0.53) and unstable spells, so it is computed and logged but not shown until a score earns a grade (`spec/decisions.md`).
| State | Enter | Exit |
|---|---|---|
| Expansion | Rebound confirmed and CRS < 40 | CRS > 50 and rising 8+ weeks |
| Late cycle | CRS > 50 and rising | S&P below 200-day for 10 days with credit widening |
| Decline | Trend break confirmed by credit or breadth | BTS > 60 |
| Capitulation | BTS > 60 | RBS > 60 → Recovery; or BTS < 40 → back to Decline (failed bottom) |
| Recovery | RBS > 60 | Breadth and credit normal 13 weeks → Expansion |

**See also §19.2** (`spec/19-product-features.md`): the empirical "when the score was here before" outcome tables, shown beside the model-based drawdown outlook and labelled separately.
