# Learning and proving skill with few events

Labels: **[sim]** = my synthetic simulation; **[reasoned]** = my argument; linked = cited, mostly from abstracts or excerpts. No real indicator or holdout data was used.

## Bottom line

1. Asking fewer, better-aimed questions can roughly double power [sim].
2. **The surrogate test gives false positives on price-based Bottoming and Rebound indicators.** Fix this first.
3. Live data cannot prove a 12-month score in useful time unless it is very strong.

**Information budget [calculated]:** a calibrated forecast against the base rate, one independent unit per year. Live years are optimistic: overlap is ignored.

| True AUC | Expected z after 50 years, base rate 40% | Same, base rate 15% | Live years to an e-value of 20, base rate 40% |
|---|---|---|---|
| 0.65 | 1.9 | 1.4 | 87 |
| 0.75 | 3.1 | 2.3 | 30 |
| 0.88 | 5.0 | 3.8 | 12 |

## Test design v2 (changed hurdles and targets need owner approval)

1. **Fix the null.** For any indicator built from the target's own price, simulate price paths (GARCH and bootstrap), then recompute indicator, episodes and labels on each path. Keep surrogates for external series only.
2. **Declare at most 12 primary hypotheses**, each with mechanism, sign, horizon and target. The yield curve gets one slot. The rest are exploratory.
3. **Use one ordered outcome for Correction and Bear Risk:** 12-month maximum fall at 5/10/15/20/30%. Fit a sign-constrained proportional-odds model with one shared slope. Bear ≤ Correction then holds. Change horizon only where the mechanism says so.
4. **Test increments.** Regress the outcome on the baseline's log-odds (volatility; the curve for recessions) plus the indicator. Test the indicator's slope.
5. **Pool all pre-2000 evidence in one statistic:** US eras plus discovery markets, weighted by effective events, under one joint null. Report eras, leave-one-episode-out and heterogeneity beside it.
6. **Control errors:** Benjamini-Hochberg (BH) at 10% on the primary family. Exploratory tests get their own 10%, labelled "hypothesis only".
7. **Estimate with shrinkage:** a hierarchical model sets effect sizes and weights, never pass/fail.
8. **Combine** survivors with equal weights, shrunk toward the baseline.
9. **Rerun M7 on this exact design.** Require false discoveries ≤ 10% under price-path, regime-switching and near-unit-root nulls. Publish its power.
10. **Freeze, then open the holdout once** for primary survivors only, with a pre-stated test pooled across the US and held-out markets.
11. **Live:** log e-values for monitoring; seek proof only on short-horizon, multi-asset volatility forecasts.

## Ranked methods

### High value

**1. Small primary family, or weighted BH.**
- *Power [sim]:* 140 tests, 12 primary, 6 of them real (average z = 2). They are found 28% of the time with BH on everything, 49% with 6:1 weights, 57% as a separate family.
- *Source:* weights set blind and averaging one are valid; poor ones cost little unless large ([Genovese et al.](https://econpapers.repec.org/RePEc:oup:biomet:v:93:y:2006:i:3:p:509-524)).
- *Skip IHW and AdaPT:* they need many tests; at 10%, AdaPT rejects at least 10 hypotheses or none ([AdaPT-GMM paper](https://arxiv.org/pdf/2106.15812)).

**2. Joint analysis instead of discover-then-replicate.**
- *Power [sim]:* with a 50-year average z of 2.5, 50% at p < 0.0062, against 5% for "discovery p < 0.0062 and 1990s p < 0.05".
- *Source:* [the same finding in genetics](https://pubmed.ncbi.nlm.nih.gov/16415888/).

**3. More markets and industries.**
- *Power [your reports]:* at AUC 0.55-0.60, pooling raised detection from 22.5% to 43.6% (`m7_pooled_v1.md`).
- *Recipe:* resample calendar blocks jointly across units; clustering by country alone ignores shared crashes. Check with a [wild cluster bootstrap](https://home.uchicago.edu/amshaikh/webfiles/wild.pdf).

**4. Ordered outcomes and matched horizons [sim, 40 years, power at 5%].**

| Signal acts | −10% label | −20% label | Ordered bands | Depth rank | 4-week depth |
|---|---|---|---|---|---|
| At once, on returns | 35-41% | 18-24% | 37-45% | 42-51% | 60-62% |
| After 6 months, on returns | 38-44% | 24-27% | 40-47% | 42-51% | 25-41% |
| At once, on volatility | 14-17% | 12-14% | 14-17% | 13-16% | 42-43% |

- Ranges cover two persistence levels. The gain over the 10% label is small; Bear Risk gains most, by borrowing from smaller falls.
- *Pitfall:* check the shared slope by threshold.

**5. Baseline-increment tests instead of Diebold-Mariano alone.**
- *Source:* for nested models, encompassing-type and adjusted-error tests have [better power](https://www.kansascityfed.org/documents/5266/pdf-rwp99-11.pdf) ([Clark-West](https://www.ecb.europa.eu/events/pdf/conferences/ftworkshop05/Clark_West.pdf)).
- *Recipe:* step 4's slope test, plus Diebold-Mariano with [fixed-smoothing critical values](https://eprints.whiterose.ac.uk/155897/).
- *Pitfall:* Clark-West shows predictive content, not a more accurate fitted forecast. Power gain not measured here.
- Giacomini-White needs [rolling windows](https://s3.amazonaws.com/real.stlouisfed.org/wp/2019/2019-011.pdf), wasting scarce events.

**6. Hierarchical partial pooling** (fixes winner's curse, noisy weights).
- *Recipe:* effect = family mean + indicator, market and horizon deviations; half-normal scales; full bootstrap covariance.
- *Power [reasoned]:* helps only if members truly share an effect. With 4 recessions the prior dominates; show both.

### Useful with care

**7. Priors from published effects.**
- *Discount:* returns were [26% lower out of sample and 58% lower after publication](https://www.gwern.net/doc/economics/2016-mclean.pdf) for stock-picking predictors. In market timing, [over a third of newer variables failed in-sample, and about half the rest did poorly out of sample](https://sfi.ch/en/publications/a-comprehensive-2022-look-at-the-empirical-performance-of-equity-premium-prediction): roughly one in three survived [reasoned].
- *Recipe:* a [robust mixture prior](https://arxiv.org/html/2412.03185v2): weight 1/3 on a normal centred at 0.42 times the published effect, 2/3 on a normal centred at zero. These weights are judgement.
- *Pitfall:* papers on 1970-1999 US data count your evidence twice; papers on post-2000 data leak the holdout. Use neither.

**8. Hierarchical testing.**
- Test composite and members in parallel, then apply [TreeBH](https://arxiv.org/abs/1705.07529v2) or closed testing with Simes.
- *Power [sim, 6 members, 1% level]:* one strong member: composite 6%, Simes 53%, Cauchy combination of both 45%. All weak: 32%, 20%, 29%.

**9. Dependent p-value combination.**
- [Cauchy](https://arxiv.org/abs/1808.09011v1) is most accurate for very small p-values, but one-sided p-values near 1 [can cancel evidence](https://pmc.ncbi.nlm.nih.gov/articles/PMC8873210).
- The harmonic mean [can lose error control](https://pmc.ncbi.nlm.nih.gov/articles/PMC6876242) under dependence. Prefer Simes.
- Stouffer needs the correlations; better, recompute it in each surrogate draw.

**10. E-values for the live record.**
- *Fixes repeated looking:* [Henzi-Ziegel](https://ar5iv.labs.arxiv.org/html/2103.08402) and [Choe-Ramdas](https://arxiv.org/abs/2110.00115) stay valid under optional stopping.
- *Recipe:* for monthly checks of 12-month outcomes, average 12 interleaved products and use Henzi-Ziegel's modified stopping rule, because recent bets are unresolved.
- *Proven:* e ≥ 20 against the volatility baseline. *Dead:* e ≥ 20 against "skill at least the promised minimum". Otherwise undecided.
- *Pitfalls:* lower power than fixed-sample tests; "dead" takes about as long as "proven" [reasoned]. Henzi-Ziegel shows the score was better at some time; Choe-Ramdas tests the average.

**11. Equal-weight combination.**
- [Combining reduces forecast variance](https://ideas.repec.org/a/oup/rfinst/v23y2010i2p821-862.html).
- *Power [reasoned]:* six equally good members multiply z by 2.4 if uncorrelated, 1.3 at correlation 0.5.

**12. Recalibration for base-rate drift.**
- Your base rate was 42% in 1970-1989 and 15% in the 1990s. Good rankings can then show negative Brier skill.
- *Recipe:* keep the slope; update only the intercept from past completed labels, shrunk to the long-run rate ([Saerens et al.](https://mlanthology.org/neco/2002/saerens2002neco-adjusting)).

### Low value for proof

**13. Local FDR.** [Correlated z-values distort it](https://pmc.ncbi.nlm.nih.gov/articles/PMC2967047).

**14. Quantile regression / growth-at-risk.** [Moments beyond the mean are poorly estimated, and no predictor gave robust tail warnings](https://www.brookings.edu/articles/when-is-growth-at-risk). Score with [weighted rules](https://arxiv.org/pdf/1512.09244), not on crash dates alone.

**15. Hazard models.** [They handle time at risk correctly](https://ideas.repec.org/a/ucp/jnlbus/v74y2001i1p101-24.html), but add no events. Use as a check.

**16. Conformal prediction.** [Adaptive conformal](https://arxiv.org/pdf/2106.00170) fixes long-run coverage of ranges, not skill.

**17. Decision value.** [Murphy diagrams](https://arxiv.org/abs/1503.08195v2) show which users benefit. No added power.

## Criticisms of round one

**1. Stouffer across periods: right direction, overclaimed.**
- It rejects only "no effect in any era". A strong effect in one era alone (z = 4) reaches p < 0.01 58% of the time [sim]. Also report a [partial-conjunction](https://arxiv.org/abs/2105.09032v1) p-value ("works in at least 2 of 3 eras").
- Weight by effective events (18 in 1970-1989, 5 in the 1990s), not years.
- 24% against 5% is weaker than it looks, because tests share labels. With pairwise correlation 0.3, pure noise reaches 24% in about 3% of runs [sim].
- Many indicators are known because they worked in these decades [reasoned].

**2. Six of the 15 survivors face an invalid null.** `coppock_curve`, `mood_momentum`, `mood_safe_haven`, `retrace_half`, `follow_through_day` and `spx_drawdown` use the S&P price to predict Bottoming or Rebound, labels defined by the same price path. In simulated markets with no predictability, IAAFT (99 surrogates, 32 markets) rejected at the 5% level [sim]:

| Indicator type → target | Falsely significant |
|---|---|
| Below 125-day average → Bottoming | 25 of 32 |
| Deep drawdown → Bottoming | 20 of 32 |
| Share retraced → Rebound | 20 of 32 |
| 125-day average → Rebound | 12 of 32 |

About 2 of 32 were expected. This is a small replica, not your pipeline. It puts `coppock_curve`'s grade A on Rebound in doubt (not itself simulated), and the advice to focus on those scores.

**3. Dropping separate replication: acceptable only with a changed claim.** Passing means "supported in training", not "replicated". About 11 US holdout corrections can confirm only strong effects.

**4. Composite-first must not be a gate.** It would hide the best signal: the curve scores 0.88 alone, the 37-member composite 0.58. Composites chosen after seeing the 15 survivors are contaminated.

**5. The closed-form null is fast, not more valid.**
- It inherits IAAFT's faults, including criticism 2.
- Series are treated as circular; [mismatched ends distort surrogates](https://ar5iv.labs.arxiv.org/html/chao-dyn/9909037). `cape` and `cpi_yoy` (persistence above 0.998) are most exposed [reasoned]. Report rejection rates by persistence, not one average.

**6. "Hurdles far stricter than intended" is only partly right.** The 0% rate mostly reflects few discoveries. In tier A (206 tests), BH's first threshold is 0.0005, already stricter than the 0.0062 hurdle. The hurdle binds in tier C.
