"""The owner's own brokerage positions (phase 3c-ii; spec/09c, CLAUDE.md §2 rule 11).

Private use only (§0 decision 4). Read-only: nothing here can place, change or cancel an order,
or move money. Positions are personal financial data: kept only under `data/private/`,
encrypted, never logged (§15b "Brokerage and portfolio data"; `docs/data-inventory.md`).
"""
