"""Saved portfolios in Supabase.

GET  /api/portfolios?client_id=...            -> {enabled, portfolios}
POST /api/portfolios {client_id, name, nav, positions}  (save or replace)
POST /api/portfolios {client_id, name, delete: true}
"""
import os
import sys
import traceback
from http.server import BaseHTTPRequestHandler

sys.path.insert(0, os.path.dirname(__file__))
from _lib import db  # noqa: E402
from _lib.http import query, read_json, send  # noqa: E402


def _cid(v) -> str:
    v = str(v or "").strip()
    if not (8 <= len(v) <= 64):
        raise ValueError("missing client_id")
    return v


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if not db.enabled():
            return send(self, 200, {"enabled": False, "portfolios": []})
        try:
            send(self, 200, {"enabled": True, "portfolios": db.list_portfolios(_cid(query(self).get("client_id")))})
        except ValueError as e:
            send(self, 400, {"error": str(e)})
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            send(self, 200, {"enabled": False, "portfolios": [], "error": f"database unavailable: {e}"[:200]})

    def do_POST(self):
        if not db.enabled():
            return send(self, 503, {"error": "database not connected"})
        try:
            b = read_json(self)
            cid, name = _cid(b.get("client_id")), str(b.get("name") or "").strip()[:80]
            if not name:
                raise ValueError("give the portfolio a name")
            if b.get("delete"):
                db.delete_portfolio(cid, name)
            else:
                pos = b.get("positions")
                if not isinstance(pos, list) or len(pos) > 200:
                    raise ValueError("positions must be a list")
                db.save_portfolio(cid, name, b.get("nav"), pos)
            send(self, 200, {"ok": True})
        except ValueError as e:
            send(self, 400, {"error": str(e)})
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            send(self, 502, {"error": f"database error: {e}"[:200]})
