# Build plan — Second Derivative

The order of the build: phases, their state, gates and kill criteria, the open decisions and the
specification map. **Not imported**: read the section you need before the work it covers.
Section numbers are global: a reference to "CLAUDE.md §N" or "`docs/buildplan.md` §N" (in code,
reports or `spec/decisions.md`) means section N wherever the map below puts it. CLAUDE.md holds
the binding rules (§2, §18) and short forms of §0, §1, §4, §5 and §15.

## 0. Map and open decisions

**In this folder**
| Path | What |
|---|---|
| `CLAUDE.md` | the rules every session needs (always loaded) |
| `.claude/rules/` | rules loaded when matching files are touched: engine code, broker and private data, reports |
| `docs/PROGRESS.md` | handoff between sessions: where the build is, next steps, items waiting on the owner (traps are in CLAUDE.md "Known failure modes"). Imported by CLAUDE.md; rewritten after each step |
| `docs/phases/` | the open phases, one work order each; `docs/archive/phases/` has the finished ones and the full original plans |
| `docs/archive/` | superseded material, kept as the record (build status history of phases 1 to 3c-i) |
| `spec/` | the detailed specification, one file per section (map below) |
| `design/` | 42 page designs (35 pages, plus seven `*Public` files showing the free-to-read pages signed out) in the "Night chart A" style, professional edition of 2026-11-18 (visual spec only, §12; file names in its table): public pages (home, how it works, pricing, sign-up, onboarding, waitlist), dashboard (full and plain view, score detail, outcome tables, time machine, data calendar), sectors, volatility (outlook, level calculator), portfolio (model portfolios, my portfolio, before holdings), analogs (closest matches, past declines index and one page), weekly brief (web, email, post-decline review), evidence (6), account (plan and billing, alerts, my rules), and two build-reference sheets (`States.dc.html`, `Locked.dc.html`) |
| `research/indicator_registry.csv` | every indicator in one table with a stable id: 674 rows = 143 core market indicators (§8.1–8.3, including 10 variants split out on 2026-11-18 and 2026-11-19) + 171 sector indicators (§9b, including 6 variants split out on 2026-12-01 and the 5 crowding and valuation rows of 2026-12-02) + 360 candidates (§8.4, including 7 negative controls and the 6 Market mood rows of 2026-11-21) |
| `research/candidate_indicators.md` / `.csv` | the 331-candidate basket (§8.4) |
| `research/final_pass_additions.md` / `.csv` | 23 final-pass candidates (§8.4) |
| `research/simulations/` | prototype calibration simulation (§10c.6) |

**Specification map.** Read the file before the work it covers; do not work from memory of it.
| § | File | Read before |
|---|---|---|
| 1, 3 | `spec/01-overview.md` | explaining what the product is or why it is designed this way |
| 4, 5, 6 | `docs/architecture.md` | changing module boundaries, the store, `asof`, the conventions or the indicator YAML schema |
| 7 | `spec/07-scores.md` | any score, weight, calibration, read-out or regime work (phase 1 step 11) |
| 8 | `spec/08-indicators.md` | writing indicator YAMLs (phase 1 step 5); adding any indicator |
| 9 | `spec/09-analog-engine.md` | the event library (phase 1 step 4) and phase 3 |
| 9b | `spec/09b-sectors.md` | phase 3b |
| 9c | `spec/09c-portfolio-risk.md` | phase 3c-i (engine, model portfolios) and 3c-ii (broker and personal positions: the owner's private use only until the legal opinion, §0 decision 4) |
| 10, 10b, 10c | `spec/10-validation.md` | labels, baselines, every test, scorecard, grade and gate report (phase 1 steps 4 and 6–12). The longest and most important file |
| 11 | `spec/11-data.md` | any ingestion work (phase 1 step 3) |
| 12 | `spec/12-ui.md` | phase 5, with `design/` |
| 13 | this file, `docs/phases/`, `docs/archive/phases/` | any phase work |
| 14 | `spec/14-legal.md` | anything public, any licensed data, the portfolio module |
| 15, 15c, 15d | `docs/standards.md` | code, tests, dependencies, performance (15); web and accessibility (15c); jobs and monitoring (15d) |
| 15b | `docs/security.md` | any sign-in, email, payment, broker, position or secret handling |
| 16 | `spec/16-context-2026-11.md` | sanity-checking the first live readings |
| 17 | `spec/17-extensions.md` | only when the owner asks |
| 19 | `spec/19-product-features.md` | the time machine, outcome tables, model portfolios, member rules, past-decline pages, data calendar, plain view, post-decline review, waitlist (phases 3c-i, 4, 5 and 6) |
| 20 | `spec/20-volatility.md` | the volatility forecast, the gap to implied volatility and the level calculator (phase 3d); anything that mentions options |
| log | `spec/decisions.md` | to see why a rule exists; append when a decision changes |

**The old build plan artifact (claude.ai/artifact/VwGHg9RsVPMofGhCgnAYr3) is partly stale.** It predates the decisions of 2026-11-08 and later: it has no Correction/Bear Risk at 10%/15% and 20%/30%, no sector scores, no §10b/§10c testing rules, treats Portfolio Risk as an extension and may still show a "short interest = squeeze fuel" line (wrong: §8.3). Use it for indicator evidence and source links only.

**Open decisions for the owner.** The build session must not decide these. The default applies until the owner answers.
| # | Decision | Needed by | Default until answered |
|---|---|---|---|
| 1 | Hold out half of the international markets for the frozen test (§10c.3) | phase 1, step 8 (before any indicator is tested) | **Decided 2026-11-19 (owner): held out.** 8 of 15 markets held out by seed 20261119 (`config/markets.yaml`, `reports/markets_v1.md`) |
| 2 | ICE credit-spread history (high-yield, CCC, BBB spreads). FRED has served only a rolling 3 years of these since April 2026; full history needs a licence | phase 2 | run without it: `baa_spread`, `ebp` and `nfci` carry credit; ICE spreads are logged live only, grade U |
| 3 | Production price and index data vendor and display licence (S&P 500, Nasdaq, sector ETFs, constituents). yfinance and Stooq are prototype-only | before any public page | prototype on yfinance/Stooq; nothing shown publicly |
| 4 | Securities-law opinion (§9c, §14; the full list of questions is at the end of §14) | before anyone but the owner uses phase 3c-ii, and before model portfolios, member rules or any paid plan are public | **2026-12-08 (owner): 3c-ii may be built for the owner's own portfolio, private use only.** Model portfolios and member rules built but kept private |
| 5 | Paid or licensed data: about 40 core indicators and 90 candidates need it; another 32 core indicators rely on press reports or manual event flags (registry `cost` column) | case by case from phase 2 | not bought; those indicators stay unbuilt and are listed as "not tested" |
| 6 | Trademark and domain checks for the name | before anything public | name used internally only |
| 7 | Weekly brief: owner approves each issue, or automatic | phase 5 | owner approves each issue |
| 8 | Hosting and monthly budget | phase 5 | owner's machine plus GitHub Actions; no public hosting |
| 9 | Subscription details. **Decided 2026-11-10: one plan, no free tier, a free trial; every signed-in user sees the same thing.** Still open: the price, monthly or yearly first, the trial length, whether a card is taken when the trial starts, and the payment provider (§12 "Subscriptions", §19.12) | before billing is switched on | placeholders in `design/Pricing.dc.html` ($24 a month or $240 a year, 14 days, card at the start); billing built but off |
| 10 | First paying customer: individuals or financial advisers (§19.10, §19.11) | before prices are set | individuals first; the waitlist page records which kind of visitor signs up |
| 11 | Canadian data: S&P/TSX index history and display licence (§19.9) | before the Canadian view | not built; `ca_balanced` model portfolio hidden |
| 12 | An outside security review before paid launch (§15b); it costs money | before billing is switched on | internal OWASP walk-through only |
| 13 | Option-chain data (OptionMetrics or Cboe DataShop) for skew-aware option-priced chances in the level calculator and for volatility outside the S&P 500 (§20.7, §20.9) | after phase 4, if at all | not bought: the calculator uses the Cboe volatility indices and says it ignores skew |

---

## 13. Build roadmap and gates

### Index
| Phase | State | Work breakdown |
|---|---|---|
| 1 | done; gate not met: percentile display chosen (`reports/phase1_gate.md`) | `docs/archive/phases/01-foundations.md` |
| 2 | done; gate met (`reports/phase2_gate.md`); regime hidden | `docs/archive/phases/02-pipeline-and-basket.md` |
| 3 | done; gate not met: analogs shown as history (`reports/phase3_gate.md`) | `docs/archive/phases/03-analog-engine.md` |
| 3b | done; gate not met: sector scores and Theme Stress hidden (`reports/phase3b_gate.md`) | `docs/archive/phases/03b-sector-scores.md` |
| 3c-i | done; gate met, accepted with a label (`reports/phase3c_gate.md`) | `docs/archive/phases/03c-i-portfolio-engine.md` |
| 3c-ii | **open**: waits on the owner's evening margin reads, then the gate | `docs/phases/03c-ii-personal-portfolio.md` |
| 3d | done; gate not met: kept private and labelled, 93-day range withheld (`reports/volatility_gate.md`) | `docs/archive/phases/03d-volatility-outlook.md` |
| 4 | **current**: step 2 (dry run) | `docs/phases/04-freeze-and-holdout.md` |
| 5, 6 | not detailed yet; phase 5 is written once the owner has reviewed the phase-4 result | the table below |

Update this table when a phase ends, and move its file to `docs/archive/phases/`.

### Deliverables and gates
The holdout (US 2000–2026 and the held-out markets) is opened once, in phase 4 (§2 rule 3). Every gate before that uses pre-2000 data.

| Phase | Weeks | Deliverables | Gate |
|---|---|---|---|
| 1. Foundations and prototype | 1–8 | Repo scaffold; store + `asof`; conventions (§5); MVP ingestion (§8.1); labels and event library v0; transforms; **validation module (§10b, §10c) with the simulation study (M7) run and hurdles frozen; held-out markets assigned by seed**; baselines (§10); Correction Risk + Bear Risk on pre-2000 data | **Pre-2000 walk-forward: Correction and Bear Risk beat the base rate and the volatility-only estimate (log loss, Diebold-Mariano p < 0.10); every MVP indicator has a training scorecard; negative controls fail; the no-look-ahead property test passes.** If the gate fails: stop and report (kill criteria below). |
| 2. Pipeline and basket | 9–14 | Automated jobs and vintages; Recession, Bottoming and Rebound scores; trend metrics; score read-outs (§7); regime machine; phase-2 free indicators; wave 1 of the candidate basket (pre-registered, §10b.10) | Data health green for 2 weeks; each score beats its baselines in pre-2000 walk-forward or is switched to percentile display; graveyard report produced |
| 3. Analog engine | 15–18 | Event library (all tiers + near misses); snapshot + DTW matching; forecast; decline type; difference report | Leave-one-episode-out on pre-2000 episodes: 80% ranges cover about 80%; beats the base-rate analog forecast |
| 3b. Sector scores | 19–23 | Sector YAMLs and point-in-time baskets; French-industry history; generic sector layer; sector-specific indicators (free sources first); pooled 3-layer model; sector labels with frozen T_s | Pre-2000 walk-forward on the industry history: sector Correction Risk beats each sector's 200-day rule and base rate in most sectors; sectors that fail are shown as "experimental" or hidden |
| 3c-i. Portfolio engine and model portfolios | 24–27 | Asset mapping and ETF look-through; factor model; conditioned scenario engine; margin and liquidation model on the leveraged model portfolio; market drawdown outlook (§7); the fixed model portfolios (§19.3). No broker connection and no personal data | Unconditioned engine passes Kupiec/Christoffersen coverage tests at 1m–1y; conditioned engine passes them on pre-2000 industry-and-bond portfolios. Pages stay private until the lawyer confirms model portfolios are general information |
| 3c-ii. Personal Portfolio Risk | 28–31 | **The owner's private use only until the legal opinion (§9c, §14; owner 2026-12-08).** `BrokerAdapter` (IBKR read-only + CSV import); personal positions; relative-movement analysis; margin from the broker | Margin model matches broker figures within tolerance; zero calls to order tools (tested); §15b brokerage rules verified |
| 3d. Volatility outlook | 32–34 | Realised-volatility estimators; the model ladder (§20.3); forecasts with a likely range at 9, 30 and 93 days; the Cboe implied indices and the gap; the level calculator on the §9c path engine; the record report. No trade suggestions of any kind (§20.1) | Pre-2000 walk-forward: the published model beats EWMA and GARCH at every horizon (QLIKE, Diebold-Mariano p < 0.10); the 80% range passes its coverage tests; the comparison with implied volatility is reported whatever it shows (`reports/volatility_gate.md`). A horizon that does not beat implied volatility is published as implied volatility and labelled |
| 4. Freeze and holdout | 35–38 | `git tag frozen-v1`; open the holdout once for everything (market scores, sectors, analogs, volatility forecasts, portfolio engine on the model portfolios); full-history walk-forward; robustness; all scorecards, Accuracy Scores and grades; outcome tables (§19.2); report; then the production refit (`production-v1`, §10 protocol 6) | Owner reviews the report and chooses: launch path, narrower product, or stop |
| 5. Web app, accounts and alerts | 39–46 | Web UI matching `design/` (§4 tech stack) to the standards in §15b and §15c; API; alerts; every page in §12; accounts, plans and billing built but switched off (§12 "Subscriptions"); the §19 features (time machine, outcome panel, member rules, past-decline pages, data calendar, plain view); the volatility pages (§20.8); changelog | Owner sign-off; OWASP walk-through in `reports/`; accessibility and colour-blind checks pass |
| 6. Live tracking | Month 11+ | Append-only live log; monitoring (§15d); monthly live-versus-backtest comparison; post-decline reviews (§19.8) | ≥3–6 months live before any paid launch |

3c-ii does not wait for the legal opinion when it is for the owner's own portfolio (owner, 2026-12-08); the opinion is still needed before anyone else connects a portfolio or sees those pages. Its 2000–2026 validation uses the scores published by the single holdout run in phase 4, so no second opening is needed.

**Waitlist page (§19.11).** Not a phase: it can be built in a day at any time once the name is cleared (§0 decision 6), and it shows no real data.

**Owner tasks in parallel:** the §0 decisions, above all the securities-law opinion (needed before anyone but the owner uses phase 3c-ii, and before model portfolios or member rules are public) and the data-vendor choice (needed before anything public).

### Kill criteria (agreed in advance)
If at the phase-1 or phase-2 gate the composite does not beat both the base rate and the volatility-only estimate on pre-2000 walk-forward, do not add indicators or tune to rescue it. Report, and the owner chooses between:
1. **Narrower product:** the volatility-only estimate, the analog engine, sector Relative Risk and Portfolio Risk, which are useful without a predictive composite.
2. **Percentile display:** show how unusual conditions are, without claiming a probability.
3. **Stop.**
