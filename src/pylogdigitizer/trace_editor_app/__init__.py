# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""trace_editor_app: pyLogDigitizer curve editor, a one-screen local browser app to check and fix traced curves.

    pip install pylogdigitizer
    pylogdigitizer-editor <data-folder>        # opens http://127.0.0.1:<free port>/

Lists every well project (.pld) in the folder, shows one curve at a time (grey dashed = the automatic trace, red = the curve now,
green = the parts you changed), and keeps every edit in the project file. "Save and update LAS" writes the edited LAS into
<data-folder>/edited_las/. Same look and shell as the app (pylogdigitizer-app); local only (127.0.0.1) and offline.
"""
from __future__ import annotations

import argparse
from pathlib import Path

__all__ = ["create_app", "main"]
STATIC = Path(__file__).parent / "static"


def create_app(data_folder: str = ".", allowed_hosts=("127.0.0.1", "localhost")):
    """The editor for the .pld projects under data_folder. Requests must name a local host and writes must come from the page itself."""
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse, Response
    from fastapi.staticfiles import StaticFiles
    from starlette.middleware.trustedhost import TrustedHostMiddleware
    from pylogdigitizer.app import STATIC as APP_STATIC
    from pylogdigitizer.app.shell import JobRunner, mount_shell
    from . import routes
    root = Path(data_folder).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"{data_folder} is not a folder")
    app = FastAPI(title="pyLogDigitizer curve editor", docs_url=None, redoc_url=None)
    app.state.root = root
    app.state.runner = JobRunner()
    mount_shell(app, app.state.runner)
    routes.install(app, root, app.state.runner)
    app.mount("/static", StaticFiles(directory=str(APP_STATIC)), name="app_static")          # the app's own style sheet and logo
    app.mount("/editor/static", StaticFiles(directory=str(STATIC)), name="editor_static")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (STATIC / "index.html").read_text(encoding="utf-8")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return Response(status_code=204)
    return app


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pylogdigitizer-editor", description="pyLogDigitizer curve editor (local browser app)")
    ap.add_argument("data_folder", nargs="?", default=".", help="folder with the well projects (.pld), sub-folders included (default: .)")
    ap.add_argument("--port", type=int, default=None, help="preferred port (a free one is picked if busy)")
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    a = ap.parse_args(argv)
    try:
        import fastapi, uvicorn  # noqa: F401
    except ImportError:
        print("The editor needs FastAPI and uvicorn: pip install fastapi uvicorn"); return 1
    from pylogdigitizer.app.shell import serve
    try:
        app = create_app(a.data_folder)
    except NotADirectoryError as ex:
        print(ex); return 1
    try:
        serve(app, "pyLogDigitizer curve editor", a.port, not a.no_browser)
    finally:
        app.state.close_editor()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
