# Security and privacy

Section numbers are global (map in `docs/buildplan.md` §0). Holds §15b.

## 15b. Security and privacy standards

The site will hold email addresses, payment relationships, members' own rules and, later, brokerage positions. Treat every one of those as something that must not leak. These rules apply from the first line of web code; "single user for now" is not a reason to skip any of them.

### Secrets
- Secrets live only in environment variables or the hosting platform's secret store. Never in the repo, in config files, in logs, in error messages or in test fixtures. `.env` is gitignored; the secret scan runs in pre-commit and CI.
- Each secret has one purpose and the least access that works. Rotate on any suspicion and at least yearly. A leaked secret is rotated first and investigated second.

### Accounts and sessions
- Passwords: at least 12 characters, hashed with argon2id, never stored or logged in any other form, never emailed. Sign-in links are single-use and expire in 15 minutes.
- Sessions are server-side, in a cookie that is `HttpOnly`, `Secure`, `SameSite=Lax`; the id is rotated at sign-in and destroyed at sign-out; 30 days idle, 12 hours for anything under Account.
- Sign-in, sign-up, reset and sign-in-link requests are rate-limited per address and per account, and answer the same way whether or not the account exists.
- Two-step sign-in (an authenticator app) is offered to everyone and required before a brokerage account can be connected.
- Changing the email, the password, the plan or the broker connection, and deleting the account, all ask for the password again and send a notice to the old address.

### Authorisation
- Deny by default. Every request for personal data checks that the row belongs to the signed-in member, in one shared function, not page by page. Tests prove a member cannot read or change another member's rules, alerts, positions or invoices by changing an id.
- There is one plan. Access checks (signed out; signed in on trial or subscribed; ended) are made on the server for every protected response. Hiding something in the page is not a control.
- No shared or default admin accounts. Admin actions are the owner's, behind two-step sign-in, and every one is written to the audit log.

### Web
- Jinja autoescaping stays on. Never mark user content as safe. Member-written text (rule actions, notes) is always escaped and never interpreted as HTML or as a template.
- Every state-changing request carries a CSRF token and uses POST. GET never changes anything.
- Headers on every response: a Content-Security-Policy that allows scripts and styles only from our own origin (so production uses a stylesheet and no inline scripts; the designs use inline styles only for portability), `Strict-Transport-Security`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: strict-origin-when-cross-origin`, and `frame-ancestors 'none'`.
- All input is validated by pydantic models at the edge: types, ranges, lengths. Reject, do not repair.
- File uploads (positions as CSV): 1 MB limit, parsed as text with a strict schema, never executed, never stored in a web-served folder. CSV downloads prefix any cell starting with `=`, `+`, `-` or `@` so a spreadsheet cannot run it.
- The server never fetches an address supplied by a user.
- Error pages show a reference number, never a stack trace or a query.

### Payments
- Card details never touch our servers: use the payment provider's hosted checkout and customer portal (§0 decision 9). We store only the provider's customer id, the plan and its status.
- Webhooks are verified by signature, handled idempotently and logged without card data. Plan status comes from the provider, not from the browser.

### Brokerage and portfolio data (§9c)
- Read-only access only. The client code has no order, transfer or instruction method at all, and a test proves it (§2 rule 11).
- Tokens are encrypted with a key held outside the database, never logged, and revoked at the provider when the member disconnects.
- Positions, balances, rule text and notes are encrypted at the field level as well as on disk. Store the minimum: no full account numbers, no names, no addresses.
- Every call to a broker is written to an append-only audit log: who, when, which endpoint, result.

### Personal data and privacy
- Keep an inventory (`docs/data-inventory.md`): each item of personal data, why it is held, where, for how long, who can read it. Nothing is collected that is not on that list.
- "Download my data" and "delete my account" work without contacting anyone (§12). Deletion removes the data within 30 days, including from backups as they roll over; invoices are kept as tax law requires and nothing else.
- No advertising or third-party tracking scripts. Usage measurement is self-hosted and cookieless, with no personal data. The only cookie is the session.
- Personal data never leaves production: no copies on a laptop, in a notebook, in a test fixture or in an issue.
- Email: SPF, DKIM and DMARC are set up before the first send; every commercial email has the sender's name, a postal address and a one-click unsubscribe; consent and its wording are recorded (§14).
- Transport is TLS 1.2 or newer everywhere, including between our own services.

### Logs, monitoring and incidents
- Application logs hold no personal data and are kept 90 days. The audit log (sign-ins, admin actions, broker calls, plan changes, data exports, deletions) is append-only and kept at least a year.
- Alert the owner on: repeated failed sign-ins, any authorisation failure on personal data, a webhook signature failure, a secret-scan hit, a failed backup.
- If personal data may have been exposed: stop the leak, tell the owner at once, write down what is known and when, and prepare the notices the law requires (§14). `SECURITY.md` and `/.well-known/security.txt` say how to report a problem.

### Before real users
- Before any second user: the checks above, a privacy notice, and a written walk-through of the OWASP Top 10 against the app, kept in `reports/`.
- Before billing is switched on: a review by an outside tester (§0 decision 12) and a restore test.
