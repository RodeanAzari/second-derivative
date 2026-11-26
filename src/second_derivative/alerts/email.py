"""Email to the owner over SMTP (CLAUDE.md §15d "Failures email the owner"; §15b "Secrets").

TLS 1.2 or newer is required: port 465 uses implicit TLS, any other port must offer STARTTLS
or nothing is sent. Credentials come only from `Settings` (environment / `.env`) and never
appear in a log line, an exception message or the message itself.
"""

import smtplib
import ssl
from collections.abc import Callable
from dataclasses import dataclass, field
from email.message import EmailMessage

from second_derivative.errors import ConfigError
from second_derivative.settings import Settings

TIMEOUT_SECONDS = 30
IMPLICIT_TLS_PORT = 465
SUBJECT_PREFIX = "[Second Derivative]"


@dataclass(frozen=True)
class SmtpConfig:
    host: str
    port: int
    user: str
    password: str = field(repr=False)
    sender: str
    to: str


def smtp_config(settings: Settings) -> SmtpConfig | None:
    """Return the SMTP settings, None when none are set; a partial set raises ConfigError."""
    password = settings.smtp_password.get_secret_value() if settings.smtp_password else ""
    values = {
        "SMTP_HOST": settings.smtp_host or "",
        "SMTP_USER": settings.smtp_user or "",
        "SMTP_PASSWORD": password,
        "ALERT_EMAIL_FROM": settings.alert_email_from or "",
        "ALERT_EMAIL_TO": settings.alert_email_to or "",
    }  # an empty line in .env (SMTP_HOST=) counts as unset
    if not any(values.values()):
        return None
    missing = sorted(k for k, v in values.items() if not v)
    if missing:
        raise ConfigError(f"email alerts half configured: set {', '.join(missing)} in .env")
    return SmtpConfig(
        host=values["SMTP_HOST"],
        port=settings.smtp_port,
        user=values["SMTP_USER"],
        password=password,
        sender=values["ALERT_EMAIL_FROM"],
        to=values["ALERT_EMAIL_TO"],
    )


def build_message(cfg: SmtpConfig, subject: str, body: str) -> EmailMessage:
    """Return a plain-text message from the alert sender to the owner."""
    msg = EmailMessage()
    msg["Subject"] = f"{SUBJECT_PREFIX} {subject}"
    msg["From"] = cfg.sender
    msg["To"] = cfg.to
    msg.set_content(body)
    return msg


def tls_context() -> ssl.SSLContext:
    """Return a certificate-checking TLS context that refuses anything older than TLS 1.2."""
    ctx = ssl.create_default_context()
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    return ctx


SmtpFactory = Callable[..., smtplib.SMTP]


def send(
    cfg: SmtpConfig,
    msg: EmailMessage,
    smtp: SmtpFactory = smtplib.SMTP,
    smtp_ssl: SmtpFactory = smtplib.SMTP_SSL,
) -> None:
    """Send `msg`; raises smtplib.SMTPException or OSError on failure (callers record the type
    only: server replies are not logged)."""
    ctx = tls_context()
    if cfg.port == IMPLICIT_TLS_PORT:
        server = smtp_ssl(cfg.host, cfg.port, timeout=TIMEOUT_SECONDS, context=ctx)
    else:
        server = smtp(cfg.host, cfg.port, timeout=TIMEOUT_SECONDS)
    with server:
        if cfg.port != IMPLICIT_TLS_PORT:
            server.ehlo()
            if not server.has_extn("starttls"):
                raise smtplib.SMTPNotSupportedError("server does not offer STARTTLS")
            server.starttls(context=ctx)
            server.ehlo()
        server.login(cfg.user, cfg.password)
        server.send_message(msg)
