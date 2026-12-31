"""The web app's server (`sd serve`): pages only, for the owner on this machine.

It reads the files `sd ui-data` writes and never the store, so it cannot hold the store's lock.
It answers only to this machine's own names (docs/security.md §15b "Web" for the headers).
"""

from collections.abc import Awaitable, Callable
from datetime import date
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.trustedhost import TrustedHostMiddleware

from second_derivative.analog.forecast import MAX_MATCHES
from second_derivative.web import analogs, evidence, pages, portfolios, sectors, volatility
from second_derivative.web.build import META, OWN_SCORES

HERE = Path(__file__).parent
LOCAL = ["127.0.0.1", "localhost"]
HEADERS = {
    "Content-Security-Policy": "default-src 'none'; style-src 'self'; font-src 'self'; "
    "img-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Cache-Control": "no-store",
}
SHORTCUTS = ("1987-10-16", "2000-03-24", "2007-10-12", "2020-02-21")
SpanName = Literal["6m", "1y", "2y", "5y", "10y", "max"]
Span = Annotated[SpanName, Query(alias="range")]
ScoreId = Literal["correction_risk", "recession_risk", "bottoming", "rebound"]


def create_app(folder: Path, data_dir: Path) -> FastAPI:
    """Return the app over the files in `folder`, read again whenever they are rebuilt, and the
    live log and volatility surfaces in `data_dir`."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL)
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    templates = Jinja2Templates(directory=HERE / "templates")
    held: dict[int, pages.AppData] = {}
    lock = Lock()  # pages are served from several threads; DuckDB's reader takes one at a time

    def data() -> pages.AppData:
        stamp = (folder / META).stat().st_mtime_ns
        with lock:
            if stamp not in held:
                fresh = pages.load(folder)
                held.clear()
                held[stamp] = fresh
            return held[stamp]

    def page(
        request: Request, name: str, nav: str, d: pages.AppData, **context: object
    ) -> Response:
        base = {"nav": nav, "meta": d.meta, "names": pages.NAMES, "today": d.weeks[-1],
                "today_market": pages.market(d, d.weeks[-1])}  # fmt: skip
        return templates.TemplateResponse(request, name, base | context)

    @app.middleware("http")
    async def headers(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        for k, v in HEADERS.items():
            response.headers[k] = v
        return response

    @app.get("/", response_class=HTMLResponse)
    def dashboard(request: Request, span: Span = "2y") -> Response:
        d = data()
        return page(
            request, "dashboard.html", "today", d, s=pages.snapshot(d, d.week(None), span, False)
        )

    @app.get("/scores/{score}", response_class=HTMLResponse)
    def score_page(request: Request, score: ScoreId, span: Span = "2y") -> Response:
        d = data()
        w = d.week(None)
        if score == pages.CHANCE:
            return page(
                request, "recession.html", "today", d, score=score, scores=OWN_SCORES, span=span,
                ranges=list(pages.RANGES), row=pages.score_row(d, score, w),
                figure=pages.figure(d, score, w, span), reading=pages.chance_reading(d, w),
            )  # fmt: skip
        return page(
            request, "score.html", "today", d, score=score, scores=OWN_SCORES, span=span,
            ranges=list(pages.RANGES), week=w, row=pages.score_row(d, score, w),
            figure=pages.figure(d, score, w, span), reading=pages.reading(d, score, w),
            moved=pages.moved(d, score, w), heat=pages.heat(d, score, w),
            indicators=pages.indicators(d, score, w), fragile=pages.fragile(d, score, w),
            quiet=score in pages.RESTING,
            falls=pages.falls(d, w) if score == "correction_risk" else None,
        )  # fmt: skip

    @app.get("/time-machine", response_class=HTMLResponse)
    def time_machine(
        request: Request, day: Annotated[date | None, Query(alias="date")] = None,
        span: Span = "2y", followed: bool = False,
    ) -> Response:  # fmt: skip
        d = data()
        w = d.week(day or date(2007, 10, 12))
        i = int(d.weeks.searchsorted(w))
        near = {"prev": d.weeks[i - 1] if i else None,
                "next": d.weeks[i + 1] if i + 1 < len(d.weeks) else None}  # fmt: skip
        return page(
            request, "time_machine.html", "time", d, s=pages.snapshot(d, w, span, True), near=near,
            shortcuts=SHORTCUTS, declines=pages.past_declines(d), first=d.weeks[0],
            after=pages.followed(d, w) if followed else None,
        )  # fmt: skip

    @app.get("/sectors", response_class=HTMLResponse)
    def sector_order(request: Request) -> Response:
        return page(request, "sectors.html", "sectors", data(), a=sectors.view(folder))

    @app.get("/analogs", response_class=HTMLResponse)
    def closest_matches(
        request: Request, score: analogs.ScoreId = "correction_risk",
        match: Annotated[int, Query(ge=1, le=MAX_MATCHES)] = 1,
    ) -> Response:  # fmt: skip
        d = data()
        return page(request, "analogs.html", "analogs", d, a=analogs.view(d, folder, score, match))

    @app.get("/portfolios", response_class=HTMLResponse)
    def model_portfolios(request: Request, mix: str | None = None) -> Response:
        d = data()
        shown = portfolios.view(data_dir, folder, d.spx, mix)
        return page(request, "portfolios.html", "portfolio", d, a=shown)

    @app.get("/evidence", response_class=HTMLResponse)
    def evidence_list(
        request: Request, show: evidence.Verdict = "all",
        find: Annotated[str, Query(max_length=80)] = "",
    ) -> Response:  # fmt: skip
        d = data()
        shown = evidence.index(d, folder, show, find)
        return page(request, "evidence.html", "evidence", d, a=shown)

    @app.get("/evidence/{indicator}", response_class=HTMLResponse)
    def evidence_page(
        request: Request, indicator: str,
        span: Annotated[SpanName | None, Query(alias="range")] = None,
    ) -> Response:  # fmt: skip
        d = data()
        shown = evidence.detail(d, folder, indicator, span)
        return page(request, "indicator.html", "evidence", d, a=shown)

    def vol(d: pages.AppData) -> volatility.VolData | None:
        with lock:
            return volatility.load(data_dir, folder, d.spx)

    @app.get("/volatility", response_class=HTMLResponse)
    def vol_outlook(request: Request) -> Response:
        d = data()
        v = vol(d)
        shown = None if v is None else volatility.outlook(v, d.spx.index[-1].date())
        return page(request, "volatility.html", "vol", d, v=shown)

    @app.get("/volatility/levels", response_class=HTMLResponse)
    def vol_levels(
        request: Request, level: Annotated[float, Query(allow_inf_nan=False)] = -5.0,
        unit: Literal["percent", "points"] = "percent", by: date | None = None,
    ) -> Response:  # fmt: skip
        d = data()
        v = vol(d)
        shown = None if v is None else volatility.calculator(v, level, unit, by)
        return page(request, "levels.html", "vol", d, v=shown)

    @app.exception_handler(HTTPException)
    def refused(request: Request, exc: HTTPException) -> Response:
        return HTMLResponse(f"<p>{exc.status_code}</p>", exc.status_code)

    @app.exception_handler(pages.NoData)
    def not_built(request: Request, exc: pages.NoData) -> Response:
        return HTMLResponse("<p>The app's data has to be rebuilt: run uv run sd ui-data</p>", 503)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"week": f"{pd.Timestamp(data().weeks[-1]):%Y-%m-%d}"}

    return app
