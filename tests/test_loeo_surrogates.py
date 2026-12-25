"""Leave-one-episode-out on one set of surrogates (spec/decisions.md 2026-12-25)."""

import copy
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from second_derivative.validation import panel as pn
from second_derivative.validation import scorecard as sc
from second_derivative.validation.metrics import auc
from second_derivative.validation.pooled_study import pooled_auc
from second_derivative.validation.surrogates import tail_p

FAST = sc.Settings(surrogates=99, boot_reps=20, noise_reps=6, noise_rep_surrogates=19,
                   alarm_reps=99, iaaft_iter=15)  # fmt: skip
WEEKS = pd.date_range("1965-01-01", "1999-12-31", freq="W-FRI")
DISC = np.asarray((WEEKS.year >= 1970) & (WEEKS.year <= 1989))


def _ar1(n: int, phi: float, rng: np.random.Generator) -> np.ndarray:
    x = np.zeros(n)
    e = rng.normal(size=n) * np.sqrt(1 - phi**2)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def _pair(seed: int, lead: float) -> tuple[np.ndarray, np.ndarray]:
    """An oriented percentile and a label; `lead`: how much of the label's state it sees."""
    rng = np.random.default_rng(seed)
    state = _ar1(len(WEEKS), 0.97, rng)
    x = lead * state + _ar1(len(WEEKS), 0.97, rng)
    return 100.0 * pd.Series(x).rank(pct=True).to_numpy(), (state > 0.9).astype(float)


def _sample(seed: int = 1, lead: float = 1.0) -> sc.UsSample:
    x, y = _pair(seed, lead)
    x[:300] = np.nan  # starts inside 1970: the run is shorter than the discovery weeks
    x[700:706] = np.nan  # stale weeks
    y[900:930] = np.nan  # weeks without a label
    n = len(WEEKS)
    return sc.UsSample(WEEKS, x, y, np.ones(n, bool), (x >= 80).astype(float), 12)


def _keep(first: str, last: str) -> np.ndarray:
    return ~np.asarray((pd.Timestamp(first) <= WEEKS) & (pd.Timestamp(last) >= WEEKS))


KEEPS = [
    np.ones(len(WEEKS), bool),
    _keep("1968-01-01", "1973-06-30"),  # the start of the run
    _keep("1978-01-01", "1981-06-30"),  # inside
    _keep("1987-01-01", "1991-12-31"),  # its end
]


def test_nothing_left_out_gives_exactly_the_tested_p() -> None:
    s, rng = _sample(), np.random.default_rng(4)
    same = copy.deepcopy(rng)
    tested = sc.m3_on(s, DISC, FAST, rng)
    assert sc.m3_windows(s, DISC, KEEPS[:1], FAST, same) == [tested]
    assert 0.0 < tested[1] < 0.5


def test_each_window_is_scored_on_the_same_surrogates_over_its_own_weeks() -> None:
    s = _sample()
    got = sc.m3_windows(s, DISC, KEEPS, FAST, np.random.default_rng(4))
    xs, _ = sc._run(s.x, s.y, DISC)
    sur = sc._surrogates(xs, FAST.surrogates, np.random.default_rng(4), FAST.iaaft_iter)
    full = np.full((len(sur), len(WEEKS)), np.nan)
    first = int(np.flatnonzero(DISC & ~np.isnan(s.x))[0])
    full[:, first : first + len(xs)] = sur
    for keep, (a, p) in zip(KEEPS, got, strict=True):
        rows = DISC & keep & ~np.isnan(s.x) & ~np.isnan(s.y)
        observed = auc(s.y[rows], s.x[rows])
        null = np.array([auc(s.y[rows], v[rows]) for v in full])
        assert (a, p) == (observed, tail_p(observed, null))
    assert len({a for a, _ in got}) == len(KEEPS)  # every window changes the statistic


def _pool() -> sc.Pool:
    pairs = [_pair(k, 1.0) for k in range(3)]
    x = np.column_stack([a for a, _ in pairs])[::4]
    y = np.column_stack([b for _, b in pairs])[::4]
    x[:80, 2] = np.nan  # a late starter
    return sc.Pool(("a", "b", "c"), WEEKS[::4], x, y, ~np.isnan(x))


def test_pooled_windows_equal_the_plain_pooled_auc_on_the_same_surrogates() -> None:
    pool = _pool()
    one, whole = pool.masks.copy(), pool.masks.copy()
    one[100:180, 0] = False
    whole[:, 1] = False  # a sample leaves the average, its surrogates stay
    masks = [pool.masks, one, whole]
    got = sc.pooled_windows(pool, masks, FAST, np.random.default_rng(2))
    assert got[0] == sc.pooled_p(pool, pool.masks, FAST, np.random.default_rng(2))
    draws = list(sc._pool_draws(pool, FAST, np.random.default_rng(2)))
    for m, (a, p) in zip(masks, got, strict=True):
        observed = pooled_auc(pool.x, pool.y, m)
        null = np.array([pooled_auc(v, pool.y, m) for b in draws for v in b])
        assert (a, p) == (observed, tail_p(observed, null))


def test_a_window_that_leaves_one_class_rests_on_its_episode() -> None:
    pool = _pool()
    a, p = sc.pooled_windows(pool, [pool.masks & (pool.y == 0)], FAST, np.random.default_rng(0))[0]
    assert np.isnan(a)
    assert p == 1.0


def _panel() -> pn.Panel:
    pairs = [_pair(k, 1.5) for k in range(2)]
    x, y = (np.column_stack([q[i] for q in pairs]) for i in (0, 1))
    w = sc.Window("1979-01", pd.Timestamp("1977-01-01"), pd.Timestamp("1981-01-01"))
    edge = sc.Window("1970-01", pd.Timestamp("1968-01-01"), pd.Timestamp("1972-01-01"))
    out = sc.Window("1995-01", pd.Timestamp("1993-01-01"), pd.Timestamp("1996-01-01"))
    return pn.Panel(("s0", "s1"), WEEKS, x, y, np.ones(x.shape, bool), (x >= 80).astype(float),
                    12, ((w, out), (edge,)))  # fmt: skip


@pytest.mark.parametrize("first_break", [False, True])
def test_the_sector_check_reads_the_tested_surrogates(first_break: bool) -> None:
    p = _panel()
    cells = pn._rows(p, *pn.DISCOVERY)
    settings = replace(FAST, loeo_first_break=first_break)
    rests, worst, worst_p = pn.loeo(p, settings, np.random.default_rng(9))
    pool = pn._monthly_pool(p, cells)
    found = {}
    for j, w in ((0, p.windows[0][0]), (1, p.windows[1][0])):
        m = pool.masks.copy()
        m[(pool.months >= w.start) & (pool.months <= w.end), j] = False
        draws = sc._pool_draws(pool, FAST, np.random.default_rng(9))
        null = np.array([pooled_auc(v, pool.y, m) for b in draws for v in b])
        found[f"s{j} {w.name}"] = tail_p(pooled_auc(pool.x, pool.y, m), null)
    assert worst_p == max(found.values())  # neither reaches 0.10, so the early stop reads both
    assert worst == max(found, key=lambda k: found[k])
    assert not rests


def test_the_check_does_not_move_the_parts_after_it() -> None:
    """The noise line is the same whether or not there is a window to leave out."""
    s = _sample(lead=3.0)
    windows = (sc.Window("1979-01", pd.Timestamp("1977-01-01"), pd.Timestamp("1981-01-01")),)

    def run(w: tuple[sc.Window, ...]) -> sc.Card:
        card = sc.Card("x", "correction_risk", "A", True, "leading", False)
        return sc.run_card(card, s, None, w, FAST, np.random.default_rng(3))

    with_check, without = run(windows), run(())
    assert with_check.loeo_worst == "1979-01"
    assert without.loeo_worst == ""
    assert with_check.noise_line == without.noise_line
