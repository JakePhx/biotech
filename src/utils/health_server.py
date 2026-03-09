"""
Health check HTTP server for Kubernetes liveness and readiness probes.
Serves GET /health (liveness) and GET /ready (readiness) on a dedicated port.
"""

from __future__ import annotations

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Callable, Optional

logger = logging.getLogger(__name__)

_ready: bool = False


def set_ready(ready: bool = True) -> None:
    """Mark the application as ready (e.g. after agents started)."""
    global _ready
    _ready = ready


def is_ready() -> bool:
    return _ready


class _HealthHandler(BaseHTTPRequestHandler):
    """Handle GET /health and GET /ready."""

    def do_GET(self) -> None:
        if self.path in ("/health", "/health/"):
            self._respond(200, {"status": "ok"})
            return
        if self.path in ("/ready", "/ready/"):
            status = 200 if _ready else 503
            self._respond(status, {"ready": _ready})
            return
        self.send_error(404)

    def _respond(self, code: int, body: dict) -> None:
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(body).encode("utf-8"))

    def log_message(self, format: str, *args: object) -> None:
        logger.debug("Health %s", args[0] if args else "")


def start_health_server(port: int = 8080) -> Optional[threading.Thread]:
    """Start health server in a daemon thread. Returns the thread or None if bind fails."""
    try:
        server = HTTPServer(("", port), _HealthHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        logger.info("Health check server started on port %d (GET /health, GET /ready)", port)
        return thread
    except OSError as e:
        logger.warning("Health server failed to bind on port %d: %s", port, e)
        return None
