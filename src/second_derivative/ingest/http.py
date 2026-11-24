"""HTTP downloads with retries. Error messages never include query parameters (API keys)."""

from collections.abc import Mapping

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from second_derivative import __version__
from second_derivative.errors import DataError

TIMEOUT_SECONDS = 120
USER_AGENT = f"second-derivative-ingest/{__version__}"


def make_session() -> requests.Session:
    """Return a session that retries GETs on connection errors, 429 and 5xx with backoff."""
    retry = Retry(
        total=4,
        backoff_factor=2.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
        raise_on_status=False,
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers["User-Agent"] = USER_AGENT
    return session


def get_bytes(
    session: requests.Session, url: str, params: Mapping[str, str] | None = None
) -> bytes:
    """Return the body of a GET; any failure raises `DataError` naming the URL without params."""
    try:
        response = session.get(url, params=params, timeout=TIMEOUT_SECONDS)
    except requests.RequestException as exc:
        raise DataError(f"download failed: {url}: {type(exc).__name__}") from None
    if response.status_code != 200:
        detail = response.text[:300].replace("\n", " ") if response.status_code < 500 else ""
        raise DataError(f"download failed: {url}: HTTP {response.status_code} {detail}".rstrip())
    return response.content


def post_json(session: requests.Session, url: str, payload: Mapping[str, object]) -> bytes:
    """Return the body of a JSON POST (no retries: POSTs are not retried by the session);
    any failure raises `DataError` naming the URL."""
    try:
        response = session.post(url, json=payload, timeout=TIMEOUT_SECONDS)
    except requests.RequestException as exc:
        raise DataError(f"download failed: {url}: {type(exc).__name__}") from None
    if response.status_code != 200:
        detail = response.text[:300].replace("\n", " ") if response.status_code < 500 else ""
        raise DataError(f"download failed: {url}: HTTP {response.status_code} {detail}".rstrip())
    return response.content
