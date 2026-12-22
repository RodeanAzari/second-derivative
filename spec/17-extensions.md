# Second Derivative spec: Extensions

Part of the master plan in `CLAUDE.md`. Section numbers are global: "§9c" means section 9c wherever it lives (map in `docs/buildplan.md` §0).

## 17. Extensions

No extensions are specified. Portfolio Risk was first planned here and became a core feature on 2026-11-08 (§9c). Future extensions are built **after** the core passes its gates and reuse the core engines rather than adding new models.

### 17.1 Future extension ideas (not yet specified)
Record new ideas here with a one-line description, then specify them in full before building.
- **Canada view:** now specified in §19.9 (later, behind §0 decision 11).
- **Risk scores for other asset classes:** Treasury drawdown (rate shock), credit, gold, bitcoin. Portfolio Risk could then condition bond and crypto paths on their own scores rather than on the equity scores alone.
- **Options-implied comparison:** now part of the level calculator (§20.7). The free version uses the Cboe volatility indices; the version built from listed option prices waits on §0 decision 13.
- **Event calendar:** now the data calendar, §19.6.
- **Alert settings and digests** per user.
- **One page per past episode.**
- **Options, bonds, futures and crypto in Portfolio Risk** (3c-ii steps 7-9, moved here by the owner on 2026-12-17 while only stocks are held): options by Black-Scholes along the paths with implied volatility rising as the market falls (skew ignored, never a suggestion, §20.1); bonds by duration, convexity and spread duration; futures as notional on their factor; crypto on a BTC factor with weekend days. Plans and done-when criteria as written in `docs/buildplan.md` §13 "Phase 3c-ii work breakdown". Until built, such a position is left out and its share of value shown.
