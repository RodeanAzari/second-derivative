# Frozen system v1

The system as it stood before the holdout was opened (phase 4 step 3). Written by hand; the tag is the record.

- Tag: `frozen-v1`, annotated, pushed 2027-01-02 01:43 EST with the owner's yes of that day. It never moves.
- Commit: `9c328f0b32b8d7670b8a7479c69053f811455b51`
- Git trees: `src` `2608dc16395a`, `config` `12207b9ad68d`, `uv.lock` `6bd4cf5852e0`
- Reports: 25, run at `f53d452` and `5499f28`, whose `src` and `config` equal the tag's.
- Data snapshot of the reports (latest ingestion, UTC): 2026-12-30 23:30:03; the store file's SHA-256 is
  `54687976594c91534d2f81a8bbeb24dbaa98faab0ca54df5add67bfc6e571520` (copy kept in
  `data/checkpoints/freeze/long/`, not in git). The holdout run reads the store as it is on the day and states its own snapshot.
- `sd freeze-check` on this commit, 2027-01-01 22:21 EST: 36 of 36 checks passed, 1,992 tests among them.
- Holdout at this moment: not opened. `reports/holdout_log.md` does not exist yet.

## What is opened, once

Nine components: `market_scores`, `volatility`, `portfolio`, `analogs`, `scorecards`, `sectors`,
`heldout_markets`, `recession_curve`, `sector_ranking`. The owner has seen all scores' full history in the web app,
so the result is labelled a "second look" (`spec/decisions.md` 2026-12-25).

## What is frozen with its weaknesses

- Correction Risk beats none of its baselines before 2000: shown as the Conditions index, a percentile.
- Recession Risk passes before 2000 on one input, the yield curve. If it misses in the holdout, its page stops showing a
  chance (`spec/07-scores.md`).
- Ten market indicators have a C, none higher; no sector indicator has a grade.
- Analogs have shown no forecast skill.
- The portfolio engine slightly understates equity tails (`reports/phase3c_gate.md`).
- Volatility grades are C, U and U: the published forecast does not beat `vol_garch` at 30 days, nor either benchmark at 93,
  and the 93-day range misses about half of its windows and is withheld (`reports/volatility_gate.md`).
- The horizon ladder failed, so Bear Risk has no row in the app.
- The sector ranking uses prices about 80 days old, and the state claims file has been refused since 2026-12-28.

## Rule from here

Any change to scores, indicators, tests or thresholds after an opening is `frozen-v2`, and its holdout result a second look
(CLAUDE.md §2 rule 3).
