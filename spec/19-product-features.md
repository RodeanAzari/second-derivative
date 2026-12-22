# Second Derivative spec: Member features and launch plan

Part of the Second Derivative specification. Read `CLAUDE.md` first: its rules (§2) and the conventions (§5) and standards (§15, §15b, §15c) it points to apply here. Section numbers are global.

## 19. Member features and launch plan (owner request 2026-11-10)

The site showed a number and proved it was tested. These features help a member do something with it and give them a reason to stay in a calm market. None of them changes a score definition, a target or a frozen threshold. Each has a page design in `design/` (file names in the §12 table); the Canadian view and the adviser pack do not. Show the owner a working page before moving to the next.

| # | Feature | Who sees it | Built in | Needs |
|---|---|---|---|---|
| 19.1 | Time machine | signed in | phase 5 | phase-4 walk-forward outputs |
| 19.2 | "When the score was here before" | signed in | phase 4 (numbers), phase 5 (page) | walk-forward scores, event library |
| 19.3 | Model portfolios under stress | signed in | phase 3c-i | portfolio engine core; lawyer's confirmation before it is public |
| 19.4 | My rules | signed in | phase 5 | alert engine, accounts |
| 19.5 | One page per past decline | public | phase 5 | event library, walk-forward outputs |
| 19.6 | Data calendar | signed in | phase 5 | FRED release calendar |
| 19.7 | Plain view | everyone | phase 5 | facts file, glossary |
| 19.8 | Post-decline review | public | phase 6 (process) | live log |
| 19.9 | Canadian market view | later | after phase 4 | §0 decision 11, own validation |
| 19.10 | Adviser pack | a separate offer, candidate only | not scheduled | §0 decisions 4 and 10 |
| 19.11 | Waitlist page | public | any time after §0 decision 6 | consent wording (§14) |
| 19.14 | Upcoming catalysts, per sector | signed in | phase 5 (page); the collection job may start earlier | sector membership lists (§0 decision 3) for earnings; an earnings-date source (§0 decision 5) |

### 19.1 Time machine
**What the member gets.** Pick any past date and see the whole dashboard as it stood at that day's close: figure, reading table, all scores, what moved them, sector table, category heat, alert log. A second panel, closed until the member opens it, shows what followed: the S&P 500 over the next 12 months, the worst drop, and whether each score's event happened.

**How.** It is the dashboard with a different as-of date (§2 rule 6): no separate code path, no separate templates. A date picker (weekly grid before 2000, every trading day after), "previous / next week" buttons, and jump links to the start of each past decline.

**Which numbers it may show.** This matters more than the page.
- Dates before launch: the **walk-forward** scores from phase 4 (the model as it would have been fitted with only the data available then). Badge: "Backtest: what the model would have said".
- Dates after launch: the **published** values from the append-only live log (§2 rule 7), never a recomputation. Badge: "As published".
- Never the production refit's fitted values for dates inside its own training sample. They look better than anything a reader could have had.
- Coverage is whatever it really was on that date (§5): early dates have fewer inputs and say so.
- Licensed raw values stay hidden exactly as on the live page (§14).

**Access.** Signed-in users only, any date. There is one plan (§12 "Subscriptions"). The four chips on the design (1987-10-16, 2000-03-24, 2007-10-12, 2020-02-21) are shortcuts to well-known dates, not a free allowance.

**Done when.** The no-look-ahead property test covers the time-machine route; for 50 random dates the page equals the cached as-of outputs byte for byte; a pre-launch date can never render without its badge (test).

### 19.2 "When the score was here before"
**What the member gets.** For each score at its current level: what followed the other times it stood about here. Shown on the score page, with a one-line summary on the dashboard ("At this level before: a 10%+ drop followed in 9 of 14 episodes; the market rose 10%+ in 3").

| Column | Meaning |
|---|---|
| Horizon | 1, 3, 6, 12 months |
| Episodes | number of **separate** past episodes at this level, not weeks |
| Event followed | share of episodes in which the score's event happened |
| Worst drop | median, and 10th to 90th percentile, of the largest fall |
| Return | median, and 10th to 90th percentile, of the S&P 500 price return |
| Rose 10%+ | share of episodes in which the market gained 10% or more instead |

**Rules.**
1. "About here" = the score within ±5 points of today's level (frozen with the regime thresholds). Weeks are grouped into episodes: a new episode starts when the score has been outside the band for 13 weeks. Overlapping weeks are not independent and are never counted as if they were.
2. Fewer than 5 episodes: show "Too few past cases to say" and no numbers.
3. Only out-of-sample scores: pre-2000 walk-forward before the holdout is opened, plus 2000–2026 after it. Before phase 4 the panel carries "Training data only".
4. Intervals by block bootstrap over episodes (§10b M1).
5. Where there are at least 5 episodes each way, split by whether the score was rising or falling.
6. The "Rose 10%+" column is required. Its job is to show the cost of acting on a warning that did not come true.
7. Wording is always past tense: "what followed", never "expected return". This is the empirical record; the model-based drawdown outlook (§7) is separate and both are labelled.
8. Every row links to the list of episodes behind it, each opening in the time machine.

### 19.3 Model portfolios under stress
**What the member gets.** The Portfolio Risk outputs (§9c: drawdown outlook by horizon, where the risk sits, past declines replayed, and for the leveraged one the margin and forced-selling view) for a fixed set of public portfolios, identical for every reader.

| Id | Portfolio | Proxy before the funds existed |
|---|---|---|
| `us_6040` | 60% US stocks, 40% US aggregate bonds | S&P 500 total return; 10-year Treasury total return |
| `global_6040` | 60% world stocks, 40% bonds | MSCI World where available, else US |
| `us_equity` | 100% US stocks | S&P 500 total return |
| `growth_heavy` | 70% Nasdaq-100, 30% S&P 500 | Nasdaq Composite |
| `ca_balanced` | 30% Canadian stocks, 30% world stocks, 40% Canadian bonds, in CAD | needs §0 decision 11 data; hidden until then |
| `us_equity_150` | 100% US stocks at 1.5× with a margin loan | as `us_equity`; shows the liquidation model |

**Rules.** Weights are fixed in `config/model_portfolios.yaml` and rebalanced monthly in the simulation. **No sliders and no "build your own mix"** until the legal opinion says a custom mix is not tailored advice (§14). No wording about which portfolio suits whom. Each page carries the engine's accuracy panel (coverage tests, §9c gate).

**Why it is split from the personal module.** It needs the factor model and the scenario engine but no broker connection and no personal data. So phase 3c becomes 3c-i (engine core and model portfolios) and 3c-ii (broker adapter, personal positions, margin from the broker). 3c-ii keeps its gate: not built before the legal opinion (§0 decision 4). 3c-i is built on schedule, but the pages are not shown publicly until the lawyer confirms that fixed model portfolios are general information.

### 19.4 My rules
**What the member gets.** A place to write down, in advance, what they will do when conditions change, and a reminder when a condition comes true. The site supplies the condition; the member writes the action.

- **Condition builder.** Up to three clauses joined by "and", each over a published quantity: a score's level against its normal level, its state (elevated, near normal, below normal), slope sign, acceleration sign, weeks rising; a sector's state; the regime; the S&P 500's distance from its high. Evaluated once a day on the published close. From §20: the 30-day volatility forecast against a number, the gap to implied volatility (narrower or wider than usual), and the chance of touching a level by a date against a number.
- **Action.** Free text, 280 characters, written by the member. The site never suggests, completes, scores or comments on it. The placeholder is "What will you do? Only you see this."
- **When it triggers.** One email ("Your rule 'margin check' is now true"), at most one per rule per week, and an entry in the rule's history. The member can add a note on what they did.
- **How often it has been true.** While a rule is being written, show whether the condition is true today, in how many weeks since 1970 it was true, in how many separate stretches, and the most recent one (walk-forward scores, badged as in §19.1). It describes the condition only and says nothing about what followed.
- **Limits.** 10 rules per member.

**Rules for the build.**
1. No action templates, no examples of actions, no preset rules. Condition examples are allowed.
2. Rule text and notes are personal data: encrypted at the field level, included in "download my data" and in account deletion, never logged, never used for anything else (§15b).
3. Rule text is user content: escaped on output, never rendered as HTML, never put in an email subject unescaped.
4. Conditions use published values only. A rule cannot reference anything a free reader could not see with a membership.
5. This is on the list for the lawyer (§14): a tool that reminds a person of their own plan should be general, but confirm.

### 19.5 One page per past decline
One public page for every bear market and correction in the event library, plus the near misses, at a stable address (`/declines/1998-russia-ltcm`). An index of all of them sits under Analogs.

Each page: the S&P 500 through the episode with the peak, the low and the recovery marked; the scores before, during and after (walk-forward, badged as in §19.1); the category heat by week for the 52 weeks before the peak; the date of the first warning and its lead time, or **"No warning: the score did not cross its warning level before this decline"** stated as plainly; false alarms in the 24 months before; the decline type; the episodes most like it; a short factual context paragraph (two to four sentences, sources cited, owner-approved); a button to open the date in the time machine.

Pages are generated from the event library and the walk-forward outputs, so they can never disagree with the backtest page. Episodes before the scores' history begins show the price history and the indicators that existed, and say what is missing.

Public-page standards (§15c) apply: title, description, canonical address, structured data, sitemap entry.

### 19.6 Data calendar
A table of the releases due in the next 14 days that feed the scores: date and time (ET), release, source, which categories and scores it feeds, the current value, and how far the release has typically moved each score (median absolute contribution on past release days). After the release the row shows the value and the contribution it made.

No forecasts of the data and no consensus estimates (licensed, and not ours to give). Source: FRED release dates API for FRED series, each provider's published schedule otherwise, and `config/events_manual.yaml` for Federal Reserve meetings. Late sources (§5 staleness) appear here with the days late.

### 19.7 Plain view
A switch in the header, "Plain | Full", remembered per person. Full is the dashboard as designed. Plain shows, for each score: the verdict sentence, the level against its normal level as one bar, the state in words (rising, falling, steady; speeding up, slowing), and the three largest movers in words. No slope or acceleration figures, no tables.

Both views are rendered from the same facts file, so they cannot disagree. Every term that appears on a page has a one-sentence definition in `config/glossary.yaml`, shown when the term is focused or tapped; wording follows the "Words" rule in §12. Default is Full; a first-time visitor on a phone gets Plain.

### 19.8 Post-decline review
A public commitment, stated on How it works: within 14 days of the S&P 500 closing 10% below its high, we publish what the scores said beforehand, right or wrong.

Contents, generated from the live log and then read and approved by the owner: each score 12, 6, 3 and 1 months before the peak and at the peak; the first warning and its lead time, or that there was none; alerts sent; false alarms in the previous 24 months; the three categories that helped most and the three that pointed the wrong way; what is being checked as a result. The same review is published when a Correction Risk reading that stood 10 or more above normal for 13 weeks reaches the end of its 12-month window with no decline. Reviews go in the brief archive and the changelog. They never change the model outside the January refit (§15).

### 19.9 Canadian market view (later)
Correction and Bear Risk for the S&P/TSX Composite and Recession Risk for Canada (C.D. Howe Institute Business Cycle Council dates in place of NBER), chosen with a "United States | Canada" switch.

Not before the US scores pass phase 4. Canada has few events, so the model is the pooled international model (§10c.3) with a market-specific intercept, and it must pass the same gates on Canadian data or it is shown as a rank. Data: Bank of Canada Valet API and Statistics Canada are free; TSX index history and its display licence are not (§0 decision 11). Until that decision, nothing is built.

### 19.10 Adviser pack (candidate, not approved)
For financial advisers: the weekly brief as a one-page PDF they may give to clients, with their firm's name beside ours. Recorded here because advisers may turn out to be the first paying customers (§0 decision 10). It needs its own licence terms (the right to pass it on is the product) and the lawyer's view on our position when an adviser hands our text to a client. Do not build until the owner approves it.

### 19.11 Waitlist page
A single public page to measure demand before the product exists: the headline, three sentences on what it is, an **illustrative** three-trace figure drawn from synthetic data and labelled "Illustration, not a real reading", and a form.

| Field | Notes |
|---|---|
| Email | required |
| "I am" | an individual investor / a financial adviser / other |
| Consent | unticked checkbox with the wording in §14; required |

Stored: email, segment, time, the exact consent wording shown, and nothing else. One confirmation email. No real scores, no real index data (§0 decision 3 still stands), no tracking scripts. The page can go up once the name is cleared (§0 decision 6) and a privacy notice exists. Report sign-ups by segment to the owner monthly: the split between individuals and advisers decides §0 decision 10.

### 19.12 Plan (owner decision 2026-11-10, and advice recorded for §0 decision 9)
**Decided:** one plan, no free tier, a free trial; every signed-in user sees the same thing (§12 "Subscriptions"). There is no "Pro" level: Portfolio Risk, when it opens, is part of the one plan. The adviser pack (§19.10), if it is ever built, is a separate offer.

**Advice, not decided:** (1) lead with the yearly price and show the monthly price second: the scores look 12 months ahead, and a monthly plan invites cancelling after a few quiet weeks; (2) 14 days is short for this product, because in a calm fortnight nothing visibly happens: consider 30 days, and let the time machine, the past-decline pages and the weekly brief carry the trial; (3) with no free tier, the public Evidence pages, the weekly brief and the past-decline pages are the only way a stranger meets the product, so keep them open and keep them good.

### 19.13 Not to be built without a new owner request
- A chat assistant that answers questions about the scores. Its answers would be tailored to the person asking, which is the line the general-information position depends on.
- Comments, forums or any member-to-member content.
- A native phone app. Fix the phone layouts and use email first.
- More scores or asset classes at launch.
- Custom-weight portfolios, before the legal opinion.
- Option trade suggestions: which strategy, strike or expiry, or when to close (§20.1). The volatility forecast and the level calculator are the whole of it.

### 19.14 Upcoming catalysts (owner request 2026-12-01)
**What the member gets.** Every sector page (§9b, all sectors) has a section "Upcoming catalysts": the scheduled events in the next 7 calendar days that matter for that sector, each with its date and time (ET), what it is, who it concerns, and a link to the official source. Market-wide events (FOMC decisions, CPI, payrolls) appear on every sector page and on the dashboard.

**What counts.** Only events that are scheduled and announced in advance. No rumours and no predictions.
| Kind | Example | Source (free first) |
|---|---|---|
| Earnings | quarterly results and calls of the sector's largest companies (top 10 by market cap, from the point-in-time membership list) | the companies' own announcements (press releases, SEC 8-K); a calendar feed needs a licence (§0 decision 5) |
| Central bank | FOMC meetings and statements, minutes, the Chair's testimony | federalreserve.gov calendar |
| Data releases | CPI, payrolls, and releases tied to a sector (housing starts for homebuilders, EIA crude inventories for energy) | the §19.6 data calendar (FRED release dates, providers' schedules) |
| Government hearings | congressional committee hearings and markups whose committee or subject concerns a sector | congress.gov API (public) |
| Regulators | FDA advisory committee meetings; others as they prove useful | FDA advisory committee calendar |
| Industry meetings | OPEC+ ministerial meetings | OPEC press releases, entered by hand |
| Policy deadlines | tariff effective dates, export-control deadlines | `config/events_manual.yaml`, entered when announced |

**Rules.**
- Facts only: what, when, and where to read more. No expected outcome, no consensus estimates (licensed, and not ours to give), no claim that an event will move the sector, no buy or sell language (§1 "what it is not"). Catalysts are not an indicator and feed no score; a catalyst type proposed as an input later goes through §10b like any indicator.
- Mapping events to sectors is done by code first: a company maps through the membership list; a committee, agency or release maps through a table in `config/catalysts.yaml` that the owner reviews. Where only a hearing's title can tell (a general committee's hearing), a language model may classify it (global rule 5: classification); the title is kept and shown, and the classification is logged.
- Every entry keeps `available_at` (when it was first announced and collected), so the time machine never shows a catalyst before it was announced (§2 rule 1). A moved or cancelled event is shown as moved or cancelled, not dropped.
- A sector with nothing scheduled shows "No scheduled catalysts found in the next 7 days" and lists the sources checked. A source that failed to update is named, not hidden (§5 staleness).
- Earnings dates from a paid calendar fall under §0 decision 5. Until the owner decides, only the top companies' own announcements are used. Without the membership lists (§0 decision 3) there are no earnings rows.

