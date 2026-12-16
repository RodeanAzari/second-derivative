# Personal data inventory (§15b "Personal data and privacy")

Every item of personal data the system holds: why, where, for how long, who can read it.
Nothing is collected that is not listed here. Today there is one person (the owner), on the
owner's machine (§0 decision 4: private use only). Update this file in the same PR as any
code that adds, moves or drops an item.

| Item | Why | Where | Kept | Who can read |
|---|---|---|---|---|
| Positions per account: symbol, asset category and sub-category, listing exchange, currency, quantity, multiplier, mark price, position value, FX rate to base, option strike/expiry/right, underlying | Drawdown, margin and relative-movement analysis (spec/09c) | `data/private/positions/*.enc`, encrypted (Fernet) under `POSITIONS_KEY` | Until `sd positions delete --yes` | The owner, with the key |
| Cash balance per currency (negative = loan) | Leverage and margin (spec/09c) | same | same | same |
| Account: base currency, the broker's account-type label, net liquidation value | Account-level outlook; registered vs margin | same | same | same |
| Margin readings per account: time read, base currency, net liquidation, maintenance requirement, excess liquidity | Margin calibration and liquidation distance (spec/09c; 3c-ii step 6) | `data/private/positions/margin/*.enc`, encrypted (Fernet) under `POSITIONS_KEY` | Until `sd positions delete --yes` | The owner, with the key |
| Which stocks and ETFs are held (their tickers), their daily prices, dividends and splits, and the factor series | Relative-movement analysis and the drawdown outlook (spec/09c; 3c-ii steps 3-5) | `data/private/positions/history/holdings.duckdb`, encrypted by DuckDB under a key derived from `POSITIONS_KEY`; raw downloads beside it in `raw/`, Fernet-encrypted, named by a hash (no ticker on disk) | Until `sd positions delete --yes` | The owner, with the key |
| Mapping: the owner's Yahoo ticker and sector overrides, sectors looked up on Yahoo | Same | `data/private/positions/mapping/holdings.enc`, Fernet | Same | Same |
| Account id | Not stored. Replaced by a 12-hex-digit keyed hash (HMAC-SHA256 under a key derived from `POSITIONS_KEY`), so files name no account | - | - | - |
| `POSITIONS_KEY` | Encrypts the above | `.env` (gitignored, mode 600) and the owner's password manager | While snapshots exist | The owner |
| `IBKR_FLEX_TOKEN`, `IBKR_FLEX_QUERY_ID` | `sd positions fetch` runs the owner's saved Flex query (the token can only fetch reports); sent only to IBKR's https addresses | `.env` (gitignored) | Until the owner removes it or it expires (set in Client Portal) | The owner |
| IBKR gateway session | `sd positions margin` reads through it | Held by IBKR's gateway program while the owner is logged in; nothing stored by us | Until the owner logs out or stops the gateway | Any program on the owner's machine while logged in: stop it after the read |
| Broker audit log: time, endpoint name, `ok` or IBKR's error code per call (no token, no payload, no account) | Proves no order call was ever made (§2 rule 11; phase-3c-ii gate) | `data/private/broker_audit.jsonl`, mode 600, append-only | Kept; not personal data, so `positions delete` leaves it | The owner |

Not held: names, addresses, full account numbers, trade history, login credentials. The
Flex report file the owner downloads is read once by `sd positions import` and not copied;
the owner deletes it after import. A report fetched by `sd positions fetch` is read in memory
and never written as XML.

Never: in git, `reports/`, logs (import logs counts only; tested), test fixtures (made-up
accounts only), issues, PR text or messages to Claude.
