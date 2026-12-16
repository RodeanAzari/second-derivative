"""Positions, cash and account figures as read from a broker, and the adapter interface.

Amounts are in the currency named next to them; `fx_to_base` converts a local amount to the
account's base currency (local x fx_to_base = base). Account ids are never kept: only
`account_key`, a keyed hash (vault.account_key), so a stolen snapshot file without the key
does not name the account.
"""

from dataclasses import asdict, dataclass
from datetime import date, datetime
from typing import Protocol

from second_derivative.errors import DataError


@dataclass(frozen=True)
class Account:
    """One brokerage account on the report date. The margin fields stay None: Activity Flex
    has no margin section, so margin comes in a `MarginReading` (kept so stored snapshots
    still load)."""

    account_key: str
    base_currency: str
    account_type: str | None  # the broker's own label, e.g. "Individual", "TFSA"
    net_liquidation: float | None  # base currency
    maintenance_requirement: float | None = None
    excess_liquidity: float | None = None


@dataclass(frozen=True)
class Position:
    """One open position. `quantity` is in units (shares, contracts, face value for bonds);
    value in local currency = quantity x multiplier x mark_price (bonds: price per 100)."""

    account_key: str
    symbol: str
    asset_category: str  # the broker's code: STK, OPT, FUT, BOND, CRYPTO, ...
    sub_category: str | None  # e.g. "ETF", "COMMON"
    listing_exchange: str | None
    currency: str
    quantity: float
    multiplier: float
    mark_price: float
    position_value: float  # local currency, as the broker reports it
    fx_to_base: float
    underlying_symbol: str | None = None
    strike: float | None = None
    expiry: date | None = None
    put_call: str | None = None  # "P" or "C"


@dataclass(frozen=True)
class Cash:
    """Ending cash in one currency (negative = a loan)."""

    account_key: str
    currency: str
    amount: float


@dataclass(frozen=True)
class Snapshot:
    """Everything read from one broker report."""

    report_date: date
    generated_at: datetime
    accounts: tuple[Account, ...]
    positions: tuple[Position, ...]
    cash: tuple[Cash, ...]

    def to_json(self) -> dict[str, object]:
        """Return a JSON-ready dict (dates as ISO strings)."""

        def plain(obj: object) -> dict[str, object]:
            out = asdict(obj)  # type: ignore[call-overload]  # every caller passes a dataclass
            return {k: (v.isoformat() if isinstance(v, date) else v) for k, v in out.items()}

        return {
            "report_date": self.report_date.isoformat(),
            "generated_at": self.generated_at.isoformat(),
            "accounts": [plain(a) for a in self.accounts],
            "positions": [plain(p) for p in self.positions],
            "cash": [plain(c) for c in self.cash],
        }

    @classmethod
    def from_json(cls, data: dict[str, object]) -> "Snapshot":
        """Inverse of `to_json`."""

        def rows(name: str) -> list[dict[str, object]]:
            value = data.get(name)
            if not isinstance(value, list):
                raise DataError(f"snapshot: '{name}' is missing or not a list")
            return value

        positions = []
        for p in rows("positions"):
            expiry = p.get("expiry")
            positions.append(
                Position(**{**p, "expiry": date.fromisoformat(expiry) if expiry else None})  # type: ignore[arg-type]  # keys written by to_json
            )
        return cls(
            report_date=date.fromisoformat(str(data["report_date"])),
            generated_at=datetime.fromisoformat(str(data["generated_at"])),
            accounts=tuple(Account(**a) for a in rows("accounts")),  # type: ignore[arg-type]  # keys written by to_json
            positions=tuple(positions),
            cash=tuple(Cash(**c) for c in rows("cash")),  # type: ignore[arg-type]  # keys written by to_json
        )


@dataclass(frozen=True)
class AccountMargin:
    """One account's margin figures as the broker reported them, in `currency` (the
    account's base currency). None where the broker reports no value."""

    account_key: str
    currency: str
    net_liquidation: float | None
    maintenance_requirement: float | None
    excess_liquidity: float | None


@dataclass(frozen=True)
class MarginReading:
    """Margin figures for every account, read live from the broker at `read_at`
    (America/New_York). Live figures: compare with a snapshot only when no trade or price
    move happened between the snapshot's close and `read_at`."""

    read_at: datetime
    accounts: tuple[AccountMargin, ...]

    def to_json(self) -> dict[str, object]:
        """Return a JSON-ready dict."""
        return {"read_at": self.read_at.isoformat(), "accounts": [asdict(a) for a in self.accounts]}

    @classmethod
    def from_json(cls, data: dict[str, object]) -> "MarginReading":
        """Inverse of `to_json`."""
        rows = data.get("accounts")
        if not isinstance(rows, list):
            raise DataError("margin reading: 'accounts' is missing or not a list")
        return cls(
            read_at=datetime.fromisoformat(str(data["read_at"])),
            accounts=tuple(AccountMargin(**a) for a in rows),
        )


class BrokerAdapter(Protocol):
    """Read-only access to one broker (spec/09c "Data access"). There is deliberately no
    method that places, changes or cancels an order or moves money (CLAUDE.md §2 rule 11);
    `tests/test_positions.py` fails if one is added."""

    def snapshot(self) -> Snapshot:
        """Return the accounts, positions and cash of the latest report."""
        ...
