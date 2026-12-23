"""Configuration from environment variables, read through one class (CLAUDE.md 15.1)."""

from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings. Every field is listed in `.env.example`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="forbid",
    )

    data_dir: Path = Path("data")
    fred_api_key: SecretStr | None = None
    # Not used: api.eia.gov refuses this machine (HTTP 403, spec/decisions.md 2026-12-23). Kept
    # because a name in .env that is not a field here stops every command.
    eia_api_key: SecretStr | None = None
    # Failure emails from the scheduled jobs (alerts/email.py); all five or none.
    smtp_host: str | None = None
    smtp_port: int = 587
    smtp_user: str | None = None
    smtp_password: SecretStr | None = None
    alert_email_from: str | None = None
    alert_email_to: str | None = None
    # Encrypts the owner's position snapshots (positions/vault.py); `sd positions init-key`.
    positions_key: SecretStr | None = None
    # IBKR Flex Web Service (positions/flex_web.py): read-only token and the saved query's id.
    ibkr_flex_token: SecretStr | None = None
    ibkr_flex_query_id: str | None = None
    # IBKR Client Portal Gateway on this machine (positions/gateway.py): margin figures.
    ibkr_gateway_url: str = "https://localhost:5000/v1/api"
