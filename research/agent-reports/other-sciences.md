# Rare-event methods from other sciences, ranked

Desk research, 2026-12-22; nothing run. Odds are my judgement: the chance of adding out-of-sample skill over a
volatility baseline V (logit on log EWMA volatility and current drawdown). **[full]** = text or page extract read;
**[abs]** = abstract or search excerpt only. "1926 OK" = free daily US market and industry returns
are enough.

**Conclusion.** Borrow the forecasting and testing machinery, not the "precursor" signals. I found no method that
reliably beats volatility at 12 months. Adopt item 1; test only items 2-4. Several papers below used
post-2000 data (the holdout), so choosing by them leaks a little.

## Worth doing

**1. Seizure prediction: statistical lessons** (a test standard; no odds)
- Idea: a warning system must beat a chance predictor that spends equal time in warning.
- For: early optimistic results [could not be reproduced](https://zendy.io/title/10.1093/brain/awl241) [abs]. Later
  forecasts of risk days ahead, from slow cycles, worked in
  [66% of validation patients](https://pmc.ncbi.nlm.nih.gov/articles/PMC7968722) [abs].
- Warning: Monte Carlo validation on realistic samples can give
  [high false-positive rates](https://www.osti.gov/scitech/biblio/21554536) [abs]; placebo-check surrogate tests.
- Code: alarm when p > c, c fixed in advance. w = share of weeks in alarm; k of n independent episodes had an alarm at
  the forecast date. Chance p = P(Binomial(n, w) >= k). Report k/n - w, and the same for V at equal w. Check by
  circularly shifting the alarms, which cluster.

**2. Medicine: discrete-time hazard, nested outcomes** (25-30%, mostly calibration)
- Idea: model the event's chance in each interval, given that it has not happened yet.
- For: bull and bear endings [depend on age and interest rates](https://econpapers.repec.org/RePEc:cpr:ceprdp:4104) [abs].
- Against: that is fit; I found no out-of-sample skill for drawdown onset.
- Data: 1926 OK, except the yield curve.
- Code: intervals k = weeks 1-4, 5-13, 14-26, 27-52; one row per as-of week and interval still at risk.
  `logit h_k = a_k + b1_k*log(vol) + b2*drawdown + b3_k*curve + b4*log(weeks since last -10%)`, ridge, fixed signs.
  `P(corr) = 1 - prod(1 - h_k)`; fit `q = P(-20% | -10%)` separately; `P(bear) = P(corr)*q`. This guarantees
  Bear <= Correction and probabilities that rise with horizon. Cluster errors by episode.

**3. Weather: ensembles and post-processing (EMOS)** (25-30%; higher for volatility than crashes)
- Idea: average imperfect models, then correct bias and spread.
- For: simple averages of HAR volatility models
  [often beat optimised weights](https://law-journals-books.vlex.com/vid/forecast-combination-puzzle-har-model-1049458133) [abs].
- Against: I found no finance test of EMOS; few events make recalibration noisy.
- Data: 1926 OK.
- Code: members EWMA, GARCH-t, GJR-t, HAR on squared returns, each simulated to P(-10% in h).
  `logit p = a + b*mean(logit p_i)`, b >= 0, shrunk to a = 0, b = 1; fit by log score on closed outcome windows. Check
  with [CORP](https://arxiv.org/abs/2008.03033) diagrams, which need no bin choice [abs].
- **Analog ensembles** (10-15% for crashes): in weather they
  [underestimate rare events](https://meetingorganizer.copernicus.org/EMS2018/EMS2018-647.pdf) [abs]. For S&P 100 variance,
  models were [statistically better in turbulent markets](https://econpapers.repec.org/RePEc:eee:intfor:v:32:y:2016:i:3:p:695-715),
  though nearest neighbours earned more trading profit [abs]. Fix: add (today's model forecast - its mean on the
  analog dates) to each analog outcome; use as one member.

**4. Seismology: Hawkes / ETAS** (30-35% at 1-4 weeks; about 5% at 12 months)
- Idea: each extreme loss temporarily raises the chance of more.
- For: on six indices a Hawkes model was
  [more reliably accurate than GARCH-EVT](https://ideas.repec.org/a/eee/intfor/v40y2024i1p324-347.html) for tail risk [abs].
- Against: in the [main early-warning paper](https://papers.tinbergen.nl/14067.pdf) [full] (S&P 500, 5 days ahead,
  Sept 2008-Jan 2013, 95% threshold) crash skill was 0.42 / 0.41 for ETAS and 0.42 / 0.42 for GARCH / GJR. ETAS won
  only for extremes of either sign (0.56 / 0.55 against 0.43 / 0.45). It predicts aftershocks, not first shocks.
- Data: 1926 OK, with many events, since they are daily losses.
- Code: event if -r_t > u, u = 95th percentile to date. `lambda_t = mu + sum K*exp(-beta*(t - t_i))`, n = K/beta < 1,
  maximum likelihood, yearly refit. Expected events in h days (my derivation; verify by simulation):
  `L*h + (lambda_t - L)*(1 - exp(-(beta-K)*h))/(beta-K)`, L = mu/(1-n). Feature: log of that over L*h, h = 20.

## Useful as parts

**5. Extreme value theory, tail index** (15% for drawdown size; 5-10% for timing)
- Idea: model the tail separately and let its thickness move.
- For: a cross-sectional tail index [predicted 4.5% higher returns](https://www.nber.org/papers/w19375) over the next
  year per standard deviation [abs]. That is a risk premium, not clearly a crash warning.
- Against: a daily version was [generally subsumed by a risk-adjusted one](https://www.aeaweb.org/conference/2024/program/paper/5hidG5Aa)
  [abs].
- Data: the original needs individual stocks (not free); industries are my substitute.
- Code: 49 industries' daily returns over lagged EWMA volatility, pooled monthly, u = 5th percentile,
  `xi = mean(ln(x/u))` for x < u. Better use: generalised Pareto tails on GARCH residuals in Portfolio Risk.

**6. Change-point detection** (10-15% for volatility; 5% for crashes)
- Idea: detect a new regime and discount older data.
- For: modelling breaks [improved log-volatility density forecasts](https://www.economics.utoronto.ca/public/workingPapers/tecipa-304.pdf) [abs].
- Against: real-time detection of very recent breaks is
  ["simply impossible"](https://openaccess.city.ac.uk/id/eprint/2590/1/structuralbreaks_manch_school_final_Feb_2013.pdf) [abs].
- Data: 1926 OK. Code: Bayesian online detection on weekly log volatility, normal-inverse-gamma prior, hazard 1/260;
  feature = P(run length < 13 weeks).

**7. Networks, percolation, contagion** (5-10%)
- Idea: tightly connected systems pass shocks on.
- For: sector spillovers [reportedly predict high S&P 500 volatility](https://eprints.soton.ac.uk/447729/) [abs].
- Against: your `absorption` scored AUC 0.47 for Correction Risk (`reports/scorecards_v2.md`).
- Data: 1926 OK. Code: 60-day industry correlations; highest cut-off at which the largest cluster holds half the
  industries; 13-week change, residualised on volatility and average correlation.

**8. Intelligence forecasting: extremising** (under 5% as a separate step)
- Idea: push averaged probabilities outward because each forecaster holds partial evidence.
- For: a logit aggregator [beat common methods](https://www.academia.edu/13898151/Combining_multiple_probability_predictions_using_a_simple_logit_model)
  on 69 events [abs].
- Against: the right amount [depends on information overlap](https://arxiv.org/abs/1406.2148) [abs]; indicators built
  from the same prices overlap heavily.
- Data: past forecasts. Code: it is b in item 3, centred on the base rate. Never fix b above 1.

## Low odds

**9. Critical slowing down** (3-5%)
- Idea: systems near a tipping point recover slowly, so autocorrelation and variance rise.
- For: evidence [before 1987](https://link.springer.com/doi/10.1007/s00181-018-1527-3), mixed later [abs].
- Against: [five indices showed none](https://pmc.ncbi.nlm.nih.gov/articles/PMC4711996/); variability rose, but 7 of 16
  Dow signals were false [full]. Picking histories that collapsed
  [inflates false positives](https://arxiv.org/abs/1210.1204) [abs].
- Data: 1926 OK. Code: log price detrended by a one-sided 25-day kernel; lag-1 autocorrelation over 500 days; its
  Kendall tau over 250.

**10. Topological data analysis** (3-5%)
- Idea: track the shape of the cloud of multi-index returns.
- For: [F1 0.50 against 0.10 for rolling volatility](https://www.mdpi.com/2073-431X/14/10/408) [full].
- Against: that is two hits in four crises with no held-out period.
- Data: 1926 OK. Code: 50-day windows of 10 volatility-scaled industries, Rips H1 landscape L2 norm.

**11. Information theory** (3-5%)
- Idea: ordered or directional price patterns signal herding.
- For: a visibility-graph model was [tested on 12 US crashes](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8699956/) [abs].
- Against: a sign-pattern measure was [near chance](https://mdpi.com/1911-8074/13/12/301/html) on large stocks [full].
- Data: 1926 OK. Code: permutation entropy, order 4, delay 1, 250 days, divided by ln(24).

**12. Log-periodic power law** (2-3%)
- Idea: bubbles grow super-exponentially with accelerating oscillations.
- For: [sealed forecasts](https://arxiv.org/abs/0911.0454) with some reported successes [abs].
- Against: only [7 of 11 Hang Seng crashes](https://arxiv.org/abs/1002.1010) fitted the claimed ranges [abs].
- Data: 1926 OK. Code: t-statistic of squared time in log price over 104 weeks.

**13. Epidemic models, nowcasting** (2-3%)
- Idea: investment ideas spread like infections.
- For: they [reproduce boom and bust](https://arxiv.org/pdf/1812.11417) [abs]. Against: I found fits, no forecasts.
- Data: needs account or search counts. Code: R = new accounts_t / new accounts_(t-4); flag R falling below 1.

**14. Reliability engineering** (2-3% beyond item 2)
- Idea: failure rate depends on age and wear.
- For: the chance that a losing streak ends [peaks after 2-3 months, then fades](https://arxiv.org/abs/1610.00259) [abs].
  Against: that is duration, not onset.
- Data: 1926 OK. Code: log-normal hazard of decline age, as one Bottoming input.

## Order of work

Adopt 1 and pre-register V; build 3; test 4 at four weeks; rebuild Correction and Bear as 2. Each must improve log score
over V with an episode-clustered interval.

**Gaps.** No independent tally of log-periodic forecasts found; seizure papers on PMC would not load. Read [abs] items in
full before they support a spec decision.
