"""One Benjamini-Hochberg family over the three scorecard runs: the market's and both sector
batches (spec/10 §10b.10(b); owner, spec/decisions.md 2026-12-28).

Each run is a command of its own that takes hours. It saves its p values in a folder named after
the code, and can only be graded with those of the other two from the same code."""

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from second_derivative.errors import DataError
from second_derivative.validation.scorecard import Card, Floats

COMMANDS = {
    "market": "sd scorecards",
    "sectors-1": "sd sector-scorecards",
    "sectors-2": "sd sector-scorecards --batch 2",
}


def folder(data_dir: Path, code: str | None) -> Path:
    """Return where the runs of this code meet. DataError for uncommitted code, whose results
    are never saved: call it before the hours of work."""
    if code is None:
        raise DataError(
            "commit the code first: a run is graded together with the other two of the same code"
        )
    return data_dir / "checkpoints" / "family" / code


def save(where: Path, run: str, cards: Sequence[Card]) -> None:
    """Save the hurdle p of the run's tested indicators (controls are no part of the family)."""
    rows = [
        (c.indicator, c.score, repr(float(c.p_hurdle)))
        for c in cards
        if c.status == "tested" and not c.control
    ]
    where.mkdir(parents=True, exist_ok=True)
    part = where / f"{run}.part"
    pd.DataFrame(rows, columns=["indicator", "score", "p"]).to_csv(part, index=False)
    part.replace(where / f"{run}.csv")


def others(where: Path, run: str) -> Floats:
    """Return the p values of the other two runs. DataError naming what still has to run."""
    rest = [r for r in COMMANDS if r != run]
    missing = [COMMANDS[r] for r in rest if not (where / f"{r}.csv").exists()]
    if missing:
        raise DataError(
            f"no report written: the grades also need {' and '.join(f'`{m}`' for m in missing)} "
            f"at this code. This run is saved; then repeat `{COMMANDS[run]}`, which will reuse it"
        )
    p = pd.concat([pd.read_csv(where / f"{r}.csv", float_precision="round_trip") for r in rest])
    return p["p"].to_numpy(dtype="float64")
