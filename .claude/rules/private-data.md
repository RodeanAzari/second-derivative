---
paths:
  - "src/second_derivative/positions/**"
  - "src/second_derivative/accounts/**"
  - "src/second_derivative/alerts/**"
  - "tests/test_positions*.py"
---
# Rules for broker, account and personal data
Full text: §15b in `docs/security.md`; inventory in `docs/data-inventory.md`.
- Broker access is read-only: no order, transfer or instruction method exists, and a test
  proves it (§2 rule 11). Every broker call goes to the append-only audit log, no payload.
- Positions, balances, account ids and anything computed from them live only under
  `data/private/`, encrypted with a key from `.env`. Never in `reports/`, logs, fixtures, issues,
  PR text or the conversation. Tests use made-up accounts.
- The owner runs `sd positions ...` on real holdings in their own terminal, not Claude.
- Collect nothing that is not in `docs/data-inventory.md`; update it with any new item.
- Tokens only in `.env` or memory; never printed, logged or committed.
