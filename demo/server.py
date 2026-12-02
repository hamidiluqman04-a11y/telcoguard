"""The public demo server: one web app serving the whole TelcoGuard story.

    /                      landing page (demo/site/index.html)
    /notebooks/*.html      static exports of notebooks 02-04 (built by demo/build.py)
    /samples/*.csv         sample files testers can upload
    /live/explore/         notebook 01 as a live app (read-only, safe to share)
    /live/insights/        notebook 05 as a live app (the churn insights tool)
    /feedback              redirects to FEEDBACK_URL if that variable is set

Notebooks 02-04 write files (split, models, reports) every time they run, so
they are never served live: visitors read their exported pages instead and
cannot retrain or overwrite the models behind the insights app.

Run from the project root (after `python demo/build.py`):

    python -m uvicorn demo.server:app --host 0.0.0.0 --port 7860
"""

from __future__ import annotations

import os
from pathlib import Path

import marimo
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, RedirectResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
SITE_DIR = PROJECT_ROOT / "demo" / "site"

REQUIRED_BUILD_OUTPUTS = [
    SITE_DIR / "notebooks" / "02_data_preprocessing.html",
    SITE_DIR / "notebooks" / "03_model_training.html",
    SITE_DIR / "notebooks" / "04_model_evaluation.html",
    PROJECT_ROOT / "models" / "final_model.json",
]
_missing = [str(p.relative_to(PROJECT_ROOT)) for p in REQUIRED_BUILD_OUTPUTS if not p.exists()]
if _missing:
    raise RuntimeError(f"Demo is not built yet (missing {_missing}). Run `python demo/build.py` first.")

live_apps = (
    marimo.create_asgi_app(include_code=True, quiet=True)
    .with_app(path="/explore", root=str(NOTEBOOKS_DIR / "01_data_exploration.py"))
    .with_app(path="/insights", root=str(NOTEBOOKS_DIR / "05_churn_insights.py"))
    .build()
)


async def feedback(request: Request) -> Response:
    url = os.environ.get("FEEDBACK_URL", "").strip()
    if url.startswith(("https://", "http://")):
        return RedirectResponse(url, status_code=302)
    return HTMLResponse(
        "<!doctype html><meta charset=utf-8><title>Feedback</title>"
        "<p style='font:16px system-ui;margin:3rem'>The feedback form has not been set up yet. "
        "<a href='/'>Back to the demo</a></p>",
        status_code=404,
    )


async def health(request: Request) -> Response:
    return Response("ok", media_type="text/plain")


app = Starlette(
    routes=[
        Route("/feedback", feedback),
        Route("/healthz", health),
        Mount("/live", app=live_apps),
        Mount("/", app=StaticFiles(directory=SITE_DIR, html=True)),
    ]
)
