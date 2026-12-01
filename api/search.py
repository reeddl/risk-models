"""GET /api/search?q=...  Ticker suggestions from Yahoo Finance's search."""
import os
import sys
from http.server import BaseHTTPRequestHandler

sys.path.insert(0, os.path.dirname(__file__))
from _lib import market  # noqa: E402
from _lib.http import query, send  # noqa: E402


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        q = (query(self).get("q") or "").strip()[:40]
        if not q:
            return send(self, 200, {"results": []})
        try:
            send(self, 200, {"results": market.search(q)})
        except Exception:  # noqa: BLE001  (suggestions are optional; the box falls back to the local list)
            send(self, 200, {"results": [], "error": "search unavailable"})
