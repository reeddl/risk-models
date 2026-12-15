"""POST /api/run  {positions: [{ticker, shares|value, sector?}], nav?, demo?, client_id?, name?, limits?}"""
import os
import sys
import traceback
from http.server import BaseHTTPRequestHandler

sys.path.insert(0, os.path.dirname(__file__))
from _lib import db, engine, market  # noqa: E402
from _lib.http import read_json, send  # noqa: E402


class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            body = read_json(self)
            nav = body.get("nav")
            out = engine.run(body.get("positions") or [], nav=float(nav) if nav else None,
                             demo=bool(body.get("demo")), fetch=market.histories,
                             limits=body.get("limits") if isinstance(body.get("limits"), dict) else None)
        except (engine.InputError, ValueError) as e:
            return send(self, 400, {"error": str(e)})
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            return send(self, 502, {"error": f"The models couldn't run: {e}"})
        cid = str(body.get("client_id") or "")[:64]
        if cid and db.enabled():
            try:
                db.log_run(cid, body.get("name"), out["demo"], out["summary"])
                out["saved_run"] = True
            except Exception:  # noqa: BLE001 - history is optional
                traceback.print_exc()
        send(self, 200, out)
