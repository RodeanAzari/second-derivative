"""What a scorecard needs from simulated markets with nothing to forecast (repair 2,
spec/decisions.md 2026-12-23): the AUC of one indicator x score on every path, per sample.
The paths themselves come from `backtest/simulated.py`.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from second_derivative.errors import DataError
from second_derivative.validation.montecarlo import mc_test

Floats = NDArray[np.float64]

SIZE_LEVEL = 0.05
SIZE_RANGE = (0.03, 0.07)  # share of held-back paths allowed below SIZE_LEVEL (check 2)
DISCOVERY = "discovery"  # the sample of the main p; on a holdout window, its scored weeks
LOEO = "loeo:"  # + the window's name: discovery without that window's weeks


@dataclass(frozen=True)
class NoiseDraw:
    """One path's own feature, label, early-warning weeks and flag (on the weekly grid), for the
    noise line. `path` is its position in the AUC arrays."""

    path: int
    x: Floats
    y: Floats
    calm: NDArray[np.bool_]
    flag: Floats


@dataclass(frozen=True)
class SimulatedNull:
    """`aucs`: sample name -> AUC on each path, NaN where the path cannot be scored on that
    sample. `garch`: discovery AUCs on GARCH paths, reported beside and never used."""

    aucs: Mapping[str, Floats]
    noise: tuple[NoiseDraw, ...] = ()
    garch: Floats = field(default_factory=lambda: np.empty(0))

    def p(self, sample: str, observed: float) -> float:
        """Return the counted one-sided p of `observed` on `sample`."""
        return simulated_p(observed, self.aucs[sample])

    def p_of_path(self, sample: str, path: int) -> float:
        """Return the p of one path's own AUC among the other paths."""
        a = self.aucs[sample]
        return simulated_p(float(a[path]), np.delete(a, path))

    def size(self) -> float:
        """Return the share of the second half of the discovery paths with a p below 0.05 against
        the first half: about 0.05 if the counted p is right."""
        a = self.aucs[DISCOVERY]
        a = a[~np.isnan(a)]
        null, held = np.sort(a[: len(a) // 2]), a[len(a) // 2 :]
        if len(null) == 0:
            raise DataError("no simulated path could be scored")
        p = (1 + len(null) - np.searchsorted(null, held, side="left")) / (1 + len(null))
        return float(np.mean(p < SIZE_LEVEL))

    def size_fault(self) -> str:
        """Return what is wrong if `size` is outside SIZE_RANGE (check 2), else ""."""
        v = self.size()
        if SIZE_RANGE[0] <= v <= SIZE_RANGE[1]:
            return ""
        return f"simulated p off on held-back paths ({v:.1%})"

    def used(self, sample: str) -> int:
        """Return how many paths `sample`'s p rests on."""
        return int(np.sum(~np.isnan(self.aucs[sample])))


def check_sizes(nulls: Mapping[tuple[str, str], SimulatedNull]) -> None:
    """Raise DataError naming every test whose size on held-back paths is outside SIZE_RANGE."""
    sizes = {k: n.size() for k, n in nulls.items()}
    bad = {k: v for k, v in sizes.items() if not SIZE_RANGE[0] <= v <= SIZE_RANGE[1]}
    if bad:
        text = ", ".join(f"{i} x {s} {v:.1%}" for (i, s), v in sorted(bad.items()))
        raise DataError(f"simulated p is off on held-back paths (check 2): {text}")


def simulated_p(observed: float, aucs: Floats) -> float:
    """Return (1 + paths at or above `observed`) / (1 + paths), over the paths with an AUC."""
    known = aucs[~np.isnan(aucs)]
    if len(known) == 0:
        raise DataError("no simulated path could be scored")
    return mc_test(observed, known).p
