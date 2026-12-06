"""Tiny helpers shared by the `api/*.py` handlers."""
import json
from urllib.parse import parse_qs, urlparse

MAX_BODY = 256 * 1024


def send(handler, status: int, payload) -> None:
    body = json.dumps(payload, allow_nan=False, default=str).encode()
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def read_json(handler) -> dict:
    n = int(handler.headers.get("Content-Length") or 0)
    if n > MAX_BODY:
        raise ValueError("request too large")
    data = json.loads(handler.rfile.read(n) or b"{}")
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    return data


def query(handler) -> dict:
    return {k: v[0] for k, v in parse_qs(urlparse(handler.path).query).items()}
