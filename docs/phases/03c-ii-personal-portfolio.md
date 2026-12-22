# Phase 3c-ii — Personal Portfolio Risk
Goal: the owner's own Interactive Brokers holdings get the drawdown, relative-movement and margin
read-outs, private and read-only, with the margin model checked against the broker's figures.
Full original text: `docs/archive/phases/03c-ii-personal-portfolio-original-plan.md`; decisions
in `spec/decisions.md` (2026-12-09, 2026-12-17).

## Implements
`spec/09c-portfolio-risk.md`; §15b "Brokerage and portfolio data" (`docs/security.md`). The
owner's private use only, one user on the owner's machine (§0 decision 4).

## Rules for every step
- Personal data (positions, balances, account ids, outputs computed from them) lives only under
  `data/private/`, encrypted at rest with a key from `.env`. It never enters `reports/`, logs,
  test fixtures, issues, PR text or the conversation: the owner runs the `sd positions`
  commands in their own terminal. Tests use made-up accounts.
- The broker client has no order, transfer or instruction method and a test proves it (§2 rule
  11). Every broker call goes to an append-only audit log.
- The engine is the unconditioned 3c-i engine; every drawdown figure carries its exceedance note.
- Nothing here is tested on 2000-2026 before phase 4. Per-holding statistics on recent prices are
  description, not a tested forecast, and are labelled so.

## Out of scope for this phase
Options, bonds, futures and crypto (original steps 7-9, moved to spec/17 §17.1: only stocks are
held; such a position is left out and its share of value shown); anyone but the owner; web
pages; ETF look-through; other brokers; option chains (§0 decision 13).

## Touches
`src/second_derivative/positions/`, `data/private/`. Relies on `portfolio/` (engine, margin).

## Steps
1. **Private store and Flex file import:** closed 2026-12-16; the owner's real report imports
   and `show` matches the IBKR screen. Flex query sections: Account Information, Cash Report,
   Net Asset Value (NAV) in Base, Open Positions (summary). Activity Flex has no margin section.
2. **IBKR fetch:** Flex part built (`sd positions fetch`, `positions/flex_web.py`; protocol from
   IBKR's v3 docs via search snippets and the `ib-flex` client, because IBKR's pages refuse
   automated reads). **Left:** one live fetch by the owner. Margin part verified 2026-12-16
   (`sd positions margin`, `positions/gateway.py`) against IBKR's maintenance margin and excess
   liquidity. Gateway notes: open `https://localhost:5000` (plain http is reset), 2FA through
   IBKR Mobile, run `sd` in a second terminal, stop the gateway after the read.
3. **Holding histories and factors:** verified 2026-12-16 (`sd positions factors --update`).
4. **Relative-movement analysis:** verified 2026-12-17 (`sd positions relative`).
5. **Personal drawdown outlook:** verified 2026-12-17 (`sd positions outlook`).
6. **Margin outlook:** built (`sd positions margin-outlook [--as-of]`,
   `positions/margin_risk.py`). Gate part 1, fixed 2026-12-17 by the owner: a scale per account
   fitted on the first evening margin read, then at least 5 later evening reads each within 10%
   of IBKR's requirement. **Left:** about 5 evening reads over 2-3 weeks by the owner, each
   `sd positions margin` after 16:00 ET plus that day's Flex report imported (a read taken while
   the market is open never pairs).
10. **Gate report** `reports/phase3c_ii_gate.md`, with no personal figures in it (pass/fail and
    error sizes as % of the requirement only; the detail stays in `data/private/`). Needs the
    reads of step 6. (Numbered as in the original plan.)

## Done when
- [ ] Margin tolerance of step 6 met on the owner's reads.
- [ ] Zero order calls: the test from step 2, and a search of the audit log.
- [ ] The §15b brokerage and privacy rules walked through item by item in the gate report.
- [ ] Report committed and shown to the owner.

## Open questions
- Is any ETF held leveraged or inverse? (Step 5 models the daily reset if so.)
