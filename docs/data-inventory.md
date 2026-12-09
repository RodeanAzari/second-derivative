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
| Account id | Not stored. Replaced by a 12-hex-digit keyed hash (HMAC-SHA256 under a key derived from `POSITIONS_KEY`), so files name no account | - | - | - |
| `POSITIONS_KEY` | Encrypts the above | `.env` (gitignored, mode 600) and the owner's password manager | While snapshots exist | The owner |

Not held: names, addresses, full account numbers, trade history, login credentials. The
Flex report file the owner downloads is read once by `sd positions import` and not copied;
the owner deletes it after import.

Never: in git, `reports/`, logs (import logs counts only; tested), test fixtures (made-up
accounts only), issues, PR text or messages to Claude.
