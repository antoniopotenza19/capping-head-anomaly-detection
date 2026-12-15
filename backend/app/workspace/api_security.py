"""Local-operator authorization; no scientific routes are exposed."""

import os
import secrets
from urllib.parse import urlparse

from fastapi import Depends, HTTPException, Request, Response

TOKEN = secrets.token_urlsafe(32)
LOOPBACK = {"localhost", "127.0.0.1", "::1"}


def operator(request: Request, response: Response) -> None:
    """Require a loopback operator request from a permitted origin."""
    response.headers["Cache-Control"] = "no-store"
    origin = request.headers.get("origin")
    if (
        os.environ.get("PLANT_LOCAL_WORKSPACE_ENABLED") != "1"
        or not request.client
        or request.client.host not in LOOPBACK
        or request.url.hostname not in LOOPBACK
        or request.headers.get("sec-fetch-site") == "cross-site"
    ):
        raise HTTPException(403, "Gestione disponibile solo nell'avvio locale operatore.")
    if origin:
        ports = {
            int(os.environ.get("PLANT_PORT", "5195")),
            int(os.environ.get("PLANT_BACKEND_PORT", "8028")),
        }
        try:
            parsed = urlparse(origin)
            valid = parsed.scheme == "http" and parsed.hostname in LOOPBACK and parsed.port in ports
        except ValueError:
            valid = False
        if not valid:
            raise HTTPException(403, "Aprire la gestione dalla pagina locale configurata.")


def authorized(request: Request, _: None = Depends(operator)) -> None:
    """Require the operator session token."""
    if not secrets.compare_digest(
        request.headers.get("x-plant-workspace-token", "").encode("utf-8"), TOKEN.encode("ascii")
    ):
        raise HTTPException(403, "Sessione locale scaduta: ricaricare la pagina.")


def call(action):
    """Translate expected application failures into HTTP validation errors."""
    try:
        return action()
    except (ValueError, OSError) as exc:
        raise HTTPException(422, str(exc)) from exc
