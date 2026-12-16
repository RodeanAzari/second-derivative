"""How each holding has moved against its market and its sector (phase 3c-ii step 4; spec/09c
"Relative-movement analysis").

Description of past prices, not a tested forecast: nothing here is validated on 2000-2026
before phase 4 (CLAUDE.md §2 rule 3), and the output says so. Inputs are daily total returns in
the holding's own currency, known on the as-of date (`history.total_return`); its market is
the S&P 500 or, for a Canadian listing, the TSX; its sector is a SPDR sector ETF. The choices
below are recorded in `spec/decisions.md` (2026-12-16) before any run on real holdings.

- Betas, captures and residual volatility use weekly returns (weeks ending Friday) over the
  last `WINDOW_WEEKS`; weekly returns soften stale closes in thinly traded names.
- Market beta is shrunk toward the sector ETF's own beta to the S&P 500 (1.0 for an ETF or a
  stock without a sector) and sector beta toward 1 (moves like its sector), by Vasicek's
  (1973) posterior mean with prior standard deviation `PRIOR_SD`: an assumption, not a
  measurement (the cross-section of betas within each sector is not in the store).
- Crisis windows are the S&P 500's down legs of 10%+ (the event library's 10% zigzag, so a
  decline inside a longer bear market counts on its own) and, for the sector comparison, the
  sector ETF's own; a holding counts in a window only if it was trading before the peak.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from second_derivative.analog.events import swing_declines
from second_derivative.errors import DataError

WEEKS_PER_YEAR = 52
WINDOW_WEEKS = 156  # three years (spec/09c: "at least 3 years where available")
MIN_WEEKS = 26  # fewer weeks: no betas, the holding is listed as too short
MIN_SIDE_WEEKS = 8  # fewest weeks behind a downside beta, a capture ratio or a crisis beta
CRISIS_DEPTH = 0.10  # market and sector declines of 10%+ (spec/09c)
PRIOR_SD = 0.5  # prior standard deviation of a beta around its sector's: assumed (see above)


@dataclass(frozen=True)
class Fit:
    """Least-squares slopes (intercept dropped), their standard errors and the residuals."""

    slopes: np.ndarray
    se: np.ndarray
    resid: np.ndarray


@dataclass(frozen=True)
class Episode:
    """One market decline the holding lived through. Returns are fractions over the window
    from the market's peak close to its trough close (both total return, the holding's own
    currency); `holding_drawdown` is the holding's worst fall from its high inside the window
    (a positive fraction). `ongoing`: the market has not yet bounced 10% off the low."""

    peak: date
    trough: date
    market_depth: float
    holding_return: float
    market_return: float
    holding_drawdown: float
    ongoing: bool


@dataclass(frozen=True)
class Relative:
    """One holding's relative movement as of a date. Betas are unitless; `idio_vol` is the
    annualised standard deviation of the residual weekly return (a fraction); capture ratios
    are the holding's geometric mean weekly return over the benchmark's, in the benchmark's up
    (or down) weeks. None where there were too few weeks or no sector."""

    weeks: int
    first: date
    beta_market: float
    beta_market_raw: float
    beta_market_se: float
    beta_market_prior: float
    beta_sector: float | None
    beta_sector_raw: float | None
    beta_sector_se: float | None
    beta_market_2f: float | None  # the market leg of the two-factor model (step 5)
    downside_beta: float | None
    up_capture_market: float | None
    down_capture_market: float | None
    up_capture_sector: float | None
    down_capture_sector: float | None
    idio_vol: float
    crisis_beta: float | None
    crisis_weeks: int
    corr_normal: float | None
    corr_stress: float | None
    crisis_ratio_market: float | None
    episodes: tuple[Episode, ...]
    crisis_ratio_sector: float | None
    sector_episodes: int


def weekly(daily: pd.Series) -> pd.Series:
    """Return daily returns (fractions) compounded into weeks ending Friday, labelled by that
    Friday."""
    if daily.empty:
        return pd.Series(dtype="float64", name=daily.name)
    index = pd.DatetimeIndex(daily.index)
    grouped = (1.0 + daily).groupby(index.to_period("W-FRI")).prod() - 1.0
    fridays = pd.PeriodIndex(grouped.index).to_timestamp(how="end").normalize()
    return pd.Series(grouped.to_numpy(), index=fridays, name=daily.name)


def ols(y: np.ndarray, x: np.ndarray) -> Fit:
    """Regress `y` on the columns of `x` (one row per week) with an intercept."""
    design = np.column_stack([np.ones(len(y)), x])
    n, k = design.shape
    if n <= k:
        raise DataError(f"{n} observation(s) cannot fit {k} coefficient(s)")
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    cov = (resid @ resid / (n - k)) * np.linalg.pinv(design.T @ design)
    return Fit(coef[1:], np.sqrt(np.clip(np.diag(cov)[1:], 0.0, None)), resid)


def shrink(raw: float, se: float, prior: float, prior_sd: float = PRIOR_SD) -> float:
    """Return Vasicek's posterior mean: `raw` weighted by prior_sd^2 / (prior_sd^2 + se^2),
    the rest on `prior`. A noisier estimate moves further toward the prior."""
    weight = prior_sd**2 / (prior_sd**2 + se**2)
    return weight * raw + (1.0 - weight) * prior


def capture(holding: pd.Series, bench: pd.Series, up: bool) -> float | None:
    """Return the up (or down) capture ratio: the holding's geometric mean return over the
    benchmark's in the weeks the benchmark rose (fell). None with fewer than `MIN_SIDE_WEEKS`."""
    mask = (bench > 0.0) if up else (bench < 0.0)
    n = int(mask.sum())
    if n < MIN_SIDE_WEEKS:
        return None
    mean_h = float(np.prod(1.0 + holding[mask].to_numpy())) ** (1.0 / n) - 1.0
    mean_b = float(np.prod(1.0 + bench[mask].to_numpy())) ** (1.0 / n) - 1.0
    return float(mean_h / mean_b)


def wealth(daily: pd.Series) -> pd.Series:
    """Return a growth-of-1 index from daily returns, starting at 1 the business day before
    the first return (that close is not stored as a return)."""
    start = pd.Timestamp(daily.index[0]) - pd.offsets.BDay(1)
    level = (1.0 + daily).cumprod()
    out: pd.Series = pd.concat([pd.Series([1.0], index=[start]), level])
    return out


def _inside(index: pd.Index, peak: pd.Timestamp, trough: pd.Timestamp) -> np.ndarray:
    return np.asarray((index > peak) & (index <= trough))


def _over(daily: pd.Series, peak: pd.Timestamp, trough: pd.Timestamp) -> pd.Series | None:
    """Return the daily returns in (peak, trough], None if the series starts after the peak."""
    if daily.empty or daily.index[0] > peak:
        return None
    return daily[_inside(daily.index, peak, trough)]


def _drawdown(daily: pd.Series) -> float:
    level = np.concatenate([[1.0], np.cumprod(1.0 + daily.to_numpy())])
    return float(1.0 - np.min(level / np.maximum.accumulate(level)))


def _windows(closes: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp, float, bool]]:
    legs = swing_declines(closes)
    last = closes.index[-1]
    out = []
    for i, d in enumerate(legs):
        if d.depth < CRISIS_DEPTH - 1e-12:
            continue
        bounced = i < len(legs) - 1 or closes.iloc[-1] >= d.trough_close * (1.0 + CRISIS_DEPTH)
        out.append((d.peak, d.trough, d.depth, not bounced and d.trough <= last))
    return out


def episodes(holding: pd.Series, market: pd.Series, sp500_close: pd.Series) -> list[Episode]:
    """Return each S&P 500 down leg of `CRISIS_DEPTH`+ (from price closes) that both the
    holding and its market lived through, with their total returns over it."""
    out = []
    for peak, trough, depth, ongoing in _windows(sp500_close):
        h, m = _over(holding, peak, trough), _over(market, peak, trough)
        if h is None or m is None or h.empty or m.empty:
            continue
        out.append(Episode(peak.date(), trough.date(), depth,
                           float(np.prod(1.0 + h.to_numpy()) - 1.0),
                           float(np.prod(1.0 + m.to_numpy()) - 1.0),
                           _drawdown(h), ongoing))  # fmt: skip
    return out


def crisis_ratio(pairs: Sequence[tuple[float, float]]) -> float | None:
    """Return the holding's summed returns over the benchmark's across declines (how many
    times as much it fell), None if there are none or the benchmark did not fall in sum."""
    held = sum(h for h, _ in pairs)
    bench = sum(b for _, b in pairs)
    return held / bench if pairs and bench < 0.0 else None


def _sector_pairs(holding: pd.Series, sector: pd.Series) -> list[tuple[float, float]]:
    pairs = []
    for peak, trough, _, _ in _windows(wealth(sector)):
        h, s = _over(holding, peak, trough), _over(sector, peak, trough)
        if h is not None and s is not None and not h.empty and not s.empty:
            pairs.append((float(np.prod(1.0 + h.to_numpy()) - 1.0),
                          float(np.prod(1.0 + s.to_numpy()) - 1.0)))  # fmt: skip
    return pairs


def _in_crisis(weeks: pd.DatetimeIndex, sp500_close: pd.Series) -> np.ndarray:
    """Weeks (labelled by Friday) that overlap an S&P 500 down leg of `CRISIS_DEPTH`+."""
    hit = np.zeros(len(weeks), dtype=bool)
    for peak, trough, _, _ in _windows(sp500_close):
        hit |= np.asarray((weeks > peak) & (weeks - pd.Timedelta(days=6) <= trough))
    return hit


def _corr(a: pd.Series, b: pd.Series) -> float | None:
    if len(a) < MIN_SIDE_WEEKS or a.std() == 0.0 or b.std() == 0.0:
        return None
    return float(np.corrcoef(a.to_numpy(), b.to_numpy())[0, 1])


def sector_prior(sector: pd.Series, sp500: pd.Series, as_of: date) -> float:
    """Return the sector ETF's beta to the S&P 500 over the last `WINDOW_WEEKS` (both daily
    total returns known on `as_of`): the prior for a stock's market beta. 1.0 (the market's
    own) if the ETF has fewer than `MIN_WEEKS`."""
    cut = pd.Timestamp(as_of)
    both = pd.concat([weekly(sector[sector.index <= cut]), weekly(sp500[sp500.index <= cut])],
                     axis=1, join="inner").dropna().iloc[-WINDOW_WEEKS:]  # fmt: skip
    if len(both) < MIN_WEEKS:
        return 1.0
    return float(ols(both.iloc[:, 0].to_numpy(), both.iloc[:, 1].to_numpy()).slopes[0])


def relative(
    holding: pd.Series,
    market: pd.Series,
    sector: pd.Series | None,
    sp500_close: pd.Series,
    as_of: date,
    prior_beta: float = 1.0,
) -> Relative:
    """Return the holding's relative movement as of `as_of` from daily total returns (holding,
    its market, its sector ETF or None) and the S&P 500's price closes; data dated after
    `as_of` are ignored. `prior_beta` is the market beta a short history is pulled toward
    (`sector_prior`, or 1.0 without a sector). Raises DataError with fewer than `MIN_WEEKS`
    weeks shared with the market."""
    cut = pd.Timestamp(as_of)
    holding, market = holding[holding.index <= cut], market[market.index <= cut]
    sp500_close = sp500_close[sp500_close.index <= cut]
    sector = None if sector is None else sector[sector.index <= cut]
    if sector is not None and sector.empty:
        sector = None
    h_w, m_w = weekly(holding), weekly(market)
    s_w = weekly(sector) if sector is not None else None
    full = pd.concat({"h": h_w, "m": m_w}, axis=1, join="inner").dropna()
    if s_w is not None:
        full = full.join(s_w.rename("s"), how="left")
    recent = full.iloc[-WINDOW_WEEKS:]
    if len(recent) < MIN_WEEKS:
        raise DataError(f"{len(recent)} week(s) of history, fewer than {MIN_WEEKS}")
    h, m = recent["h"], recent["m"]

    single = ols(h.to_numpy(), m.to_numpy())
    beta_raw, beta_se = float(single.slopes[0]), float(single.se[0])
    two = recent.dropna() if s_w is not None else None
    if two is not None and len(two) >= MIN_WEEKS:
        fit = ols(two["h"].to_numpy(), np.column_stack([two["m"], two["s"] - two["m"]]))
        b_m2, b_s = float(fit.slopes[0]), float(fit.slopes[1])
        se_m2, se_s = float(fit.se[0]), float(fit.se[1])
        resid = fit.resid
        sector_out: tuple[float | None, ...] = (shrink(b_s, se_s, 1.0), b_s, se_s,
                                                shrink(b_m2, se_m2, 1.0))  # fmt: skip
        up_s = capture(two["h"], two["s"], up=True)
        down_s = capture(two["h"], two["s"], up=False)
    else:
        resid = single.resid
        sector_out = (None, None, None, None)
        up_s = down_s = None

    down = m < 0.0
    downside = (float(ols(h[down].to_numpy(), m[down].to_numpy()).slopes[0])
                if down.sum() >= MIN_SIDE_WEEKS else None)  # fmt: skip

    stress = _in_crisis(pd.DatetimeIndex(full.index), sp500_close)
    crisis_beta = (float(ols(full["h"][stress].to_numpy(), full["m"][stress].to_numpy())
                         .slopes[0]) if stress.sum() >= MIN_SIDE_WEEKS else None)  # fmt: skip
    eps = episodes(holding, market, sp500_close)
    sector_pairs = _sector_pairs(holding, sector) if sector is not None else []
    return Relative(
        weeks=len(recent),
        first=pd.Timestamp(full.index[0]).date(),
        beta_market=shrink(beta_raw, beta_se, prior_beta),
        beta_market_raw=beta_raw,
        beta_market_se=beta_se,
        beta_market_prior=prior_beta,
        beta_sector=sector_out[0],
        beta_sector_raw=sector_out[1],
        beta_sector_se=sector_out[2],
        beta_market_2f=sector_out[3],
        downside_beta=downside,
        up_capture_market=capture(h, m, up=True),
        down_capture_market=capture(h, m, up=False),
        up_capture_sector=up_s,
        down_capture_sector=down_s,
        idio_vol=float(np.std(resid, ddof=1) * np.sqrt(WEEKS_PER_YEAR)),
        crisis_beta=crisis_beta,
        crisis_weeks=int(stress.sum()),
        corr_normal=_corr(full["h"][~stress], full["m"][~stress]),
        corr_stress=_corr(full["h"][stress], full["m"][stress]),
        crisis_ratio_market=crisis_ratio([(e.holding_return, e.market_return) for e in eps]),
        episodes=tuple(eps),
        crisis_ratio_sector=crisis_ratio(sector_pairs),
        sector_episodes=len(sector_pairs),
    )


def sentence(r: Relative, market_name: str, sector_name: str | None) -> str:
    """Return one plain sentence on how the holding moved (spec/09c), e.g. "In the 4 S&P 500
    declines of 10%+ it lived through it fell 1.8x as much as the S&P 500 ..."."""
    beta = f"3-year beta to the {market_name} {r.beta_market:.2f}"
    if r.weeks < WINDOW_WEEKS:
        beta += f" (from {r.weeks} weeks, pulled toward {r.beta_market_prior:.2f})"
    if r.crisis_ratio_market is None:
        out = f"It has lived through no S&P 500 decline of 10%+ in its history here; {beta}"
    else:
        n = len(r.episodes)
        ratio = r.crisis_ratio_market
        out = (f"In the {n} S&P 500 decline{'s' if n != 1 else ''} of 10%+ it lived through "
               f"it fell {ratio:.1f}x as much as the {market_name}; {beta}")  # fmt: skip
    if sector_name is not None and r.crisis_ratio_sector is not None:
        n = r.sector_episodes
        out += (f"; {r.crisis_ratio_sector:.1f}x as much as {sector_name} in its "
                f"{n} decline{'s' if n != 1 else ''} of 10%+")  # fmt: skip
    return out + "."
