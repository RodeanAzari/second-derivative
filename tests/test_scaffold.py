"""Scaffold checks: the package imports, the CLI runs, settings fail loudly on unknown keys."""

from pathlib import Path

import pydantic
import pytest

import second_derivative
from second_derivative import cli, errors
from second_derivative.settings import Settings


def test_version_matches_cli(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"sd {second_derivative.__version__}"


def test_cli_without_command_shows_usage(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main([]) == 2
    assert "usage: sd" in capsys.readouterr().out


def test_cli_rejects_unknown_argument() -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["--no-such-flag"])
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "cls", [errors.DataError, errors.ConfigError, errors.LicenceError, errors.ValidationError]
)
def test_every_error_is_a_project_error(cls: type[Exception]) -> None:
    assert issubclass(cls, errors.SecondDerivativeError)


def test_settings_read_env_and_hide_secret(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # no stray .env from the working copy
    monkeypatch.setenv("FRED_API_KEY", "not-a-real-key")
    settings = Settings()
    assert settings.fred_api_key is not None
    assert settings.fred_api_key.get_secret_value() == "not-a-real-key"
    assert "not-a-real-key" not in repr(settings)


def test_settings_reject_unknown_key_in_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("FRED_API_KEYY=typo\n", encoding="utf-8")
    with pytest.raises(pydantic.ValidationError):
        Settings()


def test_settings_accept_every_key_in_the_example_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A key the owner is told to add must not stop every command (EIA_API_KEY, 2026-12-23)."""
    example = Path(__file__).parents[1] / ".env.example"
    keys = [k.split("=")[0] for k in example.read_text(encoding="utf-8").splitlines()
            if "=" in k and not k.startswith("#")]  # fmt: skip
    assert {k.lower() for k in keys} == set(Settings.model_fields)
    for key in keys:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(
        example.read_text(encoding="utf-8").replace("EIA_API_KEY=", "EIA_API_KEY=not-a-real-key"),
        encoding="utf-8",
    )
    settings = Settings()
    assert settings.eia_api_key is not None
    assert settings.eia_api_key.get_secret_value() == "not-a-real-key"
    assert "not-a-real-key" not in repr(settings)
