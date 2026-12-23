# Indicator audit: is part of the failure self-inflicted?

**Yes, in part.** Recession Risk and the industry-panel indicators lose real signal to construction. Correction Risk mostly does not. One bug works the other way and props up one of the two graded indicators.

**Method.** [measured] = my check on cached weekly percentiles. Weeks end 1998-12 and prices end 1999-12-31; "discovery" = 1970-1989. All checks were made after seeing the reports: reasons to pre-register a change, not to award grades. No post-1999 outcomes or held-out market values were used; one metadata query read only the count and first date of the OECD share-price series. Paths are under `src/second_derivative/` unless stated.

## A. Confirmed bugs, by likely effect

**1. On/off flags are ranked by drift, not by the signal.** `backtest/features.py:224,234,288` turns a 0/1 flag into an expanding percentile, and `backtest/scorecards.py:219` tests that. All "off" weeks should tie. Instead their value creeps with the flag's past frequency (Coppock "off" runs from 39.7 to 43.9), and AUC rewards the creep.

| Discovery AUC [measured] | As tested | True flag |
|---|---|---|
| `coppock_curve`, Rebound | 0.871 | 0.687 |
| `curve_10y3m_uninvert`, Recession | 0.668 | 0.473 |
| `curve_10y3m_uninvert`, Correction | 0.621 | 0.486 |

- Among Coppock "off" weeks alone, the drift scores 0.835.
- The true Coppock flag has p of about 0.0008 (8 of 10,900 surrogates). The tier-C hurdle is 0.00023, so **its A grade would not survive**.
- *Fix:* add `scale: flag` to the YAML schema; for those, `prepare` passes `f.value` (0/1), not `f.pct`. Rerun every flag and mostly-zero indicator: `geomagnetic_storms`, `sad_night_length`, `halloween`, `lunar_phase`, `follow_through_day`, `industry_runup_accel`, `drawdown_speed`, `spx_days_below`. Test: a constant-off stretch must have AUC 0.5.

**2. Coincident indicators are judged on a leading test.** `sahm` pre-registers `statistic: detection_speed`, but nothing in `src` reads that field beyond its declaration (`indicators/schema.py:233`). The hurdle is always the AUC against "a recession starts in the next 12 months" (`validation/scorecard.py:517`). Detection quality only enters the score afterwards (`:541`).
- Affected: also `cfnai_ma3`, `chauvet_piger`, `sos_indicator`, `uv_recession_classifier`.
- *Fix:* for `timing: coincident`, compute the hurdle p from detection quality or from AUC against "in recession now".

**3. Panels with revisions or mixed lags cannot be tested, and the reason shown is wrong.** `backtest/features.py:152` raises, and the card says "no usable data before 2000".
- `global_equity_breadth` has inputs from 1950. `state_labor_stress` and `state_diffusion` hit the same error but probably still have too few recessions.
- *Fix:* give the live path the panel staleness rule `_replay_path` already uses. Filter held-out countries out of the OECD panel first.

## B. Design choices that cost signal, by likely effect

**1. Recession weeks count as "no recession coming".** `backtest/labels.py:134-146` labels weeks inside a recession 0 unless another starts. Stress peaks there, so good indicators are penalised; these weeks are 25% of discovery negatives. [measured]

| Discovery AUC | All weeks | Outside recessions |
|---|---|---|
| Recession composite (raw) | 0.639 | 0.815 |
| `curve_10y3m` | 0.886 | 0.953 |
| `anxious_index` | 0.794 | 0.929 |
| `permits` | 0.707 | 0.842 |
| Mean of 37 members | 0.601 | 0.682 |

- Composite surrogate p: about 0.17 to 0.03. `tpu_index` and `philly_future_activity` fall.
- The reported 0.58 scores yearly refitted probabilities from 1974. The composite's own rank scores 0.73 over 1970-98, 0.84 outside recessions. The curve alone still wins (0.92).
- *Fix (owner: target change):* set the label to NaN while a recession is under way; show "recession under way" separately.

**2. Industry prices are treated as unknown for 75 days.** `config/publication_lags.yaml:137` uses the French library's posting delay, though the prices were public the same day. That is too late to time a low within 63 trading days. My rebuild at 75 days matches the reported AUCs (0.439 against 0.433; 0.444 against 0.446). [measured]

| Bottoming AUC, 75 days late / 1 day | 1970-89 | 1950-69 |
|---|---|---|
| `avg_correlation` | 0.439 / 0.597 | 0.286 / 0.779 |
| `industry_drawdown_breadth` | 0.444 / 0.695 | 0.280 / 0.687 |

- `bank_equity_crash` improves slightly, `return_dispersion` does not; `absorption` was not checked.
- *Fix (owner):* lag 1 day for history, but only with a live same-day source (sector ETFs or indices); otherwise backtest and live differ (rule 6).

**3. Gates a true Recession signal cannot pass.**
- Grade B needs 5 events (`validation/score.py:165`) and A needs 8 (`:160`). 1970-1999 has 4 recessions, so **C is the best possible grade**.
- False-discovery families are per tier across all scores (`validation/scorecard.py:588`). `curve_10y3m` (p 0.0037) and `near_term_forward_spread` (p 0.0030) clear the 0.0062 hurdle but get q = 0.121 among 98 tests. Within the 25 tier-A recession tests q would be about 0.046, and both would pass.
- Leave-one-episode-out drops 104 weeks before the peak through to recovery. The 1973 window is **48% of discovery weeks** and 58% of recession positives, then p < 0.10 is demanded of the rest (`:48`). The curve passes; weaker true signals may not.
- *Fix (owner: frozen):* families per score; all pre-2000 years; leave out 52 weeks before the peak to the trough.

**4. Tests that are near null by construction.** `halloween` has a 12-month label, and every 12-month window holds one full summer and one full winter. `lunar_phase`, `geomagnetic_storms`, `weather_mood` and `sad_night_length` are day-to-season effects; their own YAMLs say the 12-month target is much longer than the effect.
- *Fix:* use the published horizon, or make them controls outside the families.

**5. Five years of warm-up on already short series.** `min_history_months` is 60 everywhere. `nfci` and `ebp` start in the early 1970s but score from 1978, losing the 1973 bear market and recession (5 bear spells instead of 11). `curve_10y2y` starts 1976-06, scores from 1981-06, misses the 1980 recession and is rejected with 2 events (3 needed).
- *Fix:* 24 months, or splice an older series (`source.splice` exists).

**6. Discovery needs 3 events in 1970-1989** (`validation/scorecard.py:51`). `vix_level`, `vrp` and `mood_vix_gap` have 3 Bottoming events before 2000 but none in that window, so they can never be tested.
- *Fix:* one pre-2000 test; splice realised volatility before 1990.

**7. History before 1950 is ignored.** `backtest/window.py` starts the grid in 1950. The store holds Shiller data from 1871, Baa and industrial production from 1919, French industries from 1926, S&P closes from 1927-12 and T-bills from 1934.
- 1919-1949 has 7 recession starts; the curve could use only 3 (bills start in 1934).
- Cautions: the 1928-49 Correction base rate is 58%, and the all-time-high rule finds only 2 declines peaking before 1950, so Bottoming and Rebound would need another rule.

**8. The composite dilutes its best input.** `scores/composite.py:77,88` weights equally within categories. For Recession, the curve shares monetary's 10% with inflation, oil and un-inversion; macro has 50%, including the coincident members.
- *Fix:* curve first; add a member only if it improves on the curve.

## C. Suspicions, not verified

- `geomagnetic_storms` (p 0.0003) and `sad_night_length` (p 0.00006) may owe their low p-values to bug A1.
- `broker_dealer_leverage`: its YAML says the time-series claim is unverified. From memory, related work finds the opposite sign; check the paper, do not flip on our data.
- `baa_spread` for Correction (AUC 0.34): the YAML's evidence is about recessions and bear markets. From memory, published pre-crisis evidence is of *low* spreads: a new indicator, not a sign flip.
- `housing_collateral`: a cointegration residual in the paper, a trending ratio here (at or above its 95th percentile in 38% of weeks).
- `industry_runup`: the paper predicts that industry's crash over two years, not the market's over one.

## D. Checked and not the cause

- **Percentile saturation:** only `housing_collateral`, `curve_10y3m` and `oil_shock` spend over 20% of weeks in a 5% tail.
- **Early-warning mask:** the Correction composite scores 0.582 on all weeks and 0.583 near highs.
- **CAPE's 153-day lag:** a fresh price does not help (Correction 0.614 to 0.601).
- **"S&P or Nasdaq":** Nasdaq alone adds 6.7 points to a 42% base rate; minor.
- **Firth/CPCV:** cannot fail a good ranker at the hurdle, which uses AUC only.
- **Re-ranking the composite:** harmless (rank correlation with raw 0.99).

## Order of work

A1 first (a grade depends on it); then A2, B1 and B3 as one pre-registered Recession redesign; then B2. All before `frozen-v1`.
