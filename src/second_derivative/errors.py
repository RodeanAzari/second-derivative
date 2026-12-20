"""The project's one exception hierarchy (CLAUDE.md 15.2)."""


class SecondDerivativeError(Exception):
    """Base class for every error this package raises on purpose."""


class DataError(SecondDerivativeError):
    """Bad, missing or inconsistent data from a source or the store."""


class ConfigError(SecondDerivativeError):
    """A configuration file or setting is missing or invalid."""


class LicenceError(SecondDerivativeError):
    """An action would break a data licence (CLAUDE.md 2 rule 9)."""


class ValidationError(SecondDerivativeError):
    """A validation test, scorecard or gate could not be computed as specified."""


class HoldoutError(SecondDerivativeError):
    """The holdout guard refused an opening (CLAUDE.md 2 rule 3)."""
