"""Daily prices from Yahoo Finance for the web app.

Uses the package's chart parser (`riskmodels.sources.yahoo.parse_chart`) with a small
in-memory cache, since a warm function instance serves several runs.
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from . import paths  # noqa: F401
from riskmodels.sources.yahoo import parse_chart

CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
SEARCH_URL = "https://query2.finance.yahoo.com/v1/finance/search"
UA = "Mozilla/5.0 (compatible; riskmodels-web/0.1)"
_CACHE: dict[str, tuple[float, object]] = {}
TTL = 6 * 3600


def _get(url: str, params: dict, timeout: float = 12.0) -> bytes:
    full = f"{url}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(full, headers={"User-Agent": UA, "Accept": "application/json"})
    last = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001 - retry any transport error
            last = e
            time.sleep(0.4 * (attempt + 1))
    raise last


def history(symbol: str, years: float = 3.0):
    key = f"h:{symbol}:{years}"
    hit = _CACHE.get(key)
    if hit and time.time() - hit[0] < TTL:
        return hit[1]
    now = int(time.time())
    raw = _get(CHART_URL.format(symbol=urllib.parse.quote(symbol)), {
        "period1": now - int(years * 365.25 * 86400), "period2": now + 86400,
        "interval": "1d", "events": "div,split", "includeAdjustedClose": "true",
    })
    df = parse_chart(json.loads(raw))
    _CACHE[key] = (time.time(), df)
    return df


def histories(symbols, years: float = 3.0) -> tuple[dict, dict]:
    """Fetch many symbols in parallel. Returns (frames, errors)."""
    frames, errors = {}, {}

    def one(s):
        try:
            return s, history(s, years), None
        except Exception as e:  # noqa: BLE001
            return s, None, str(e)[:200]

    with ThreadPoolExecutor(max_workers=12) as ex:
        for s, df, err in ex.map(one, list(dict.fromkeys(symbols))):
            if err is not None or df is None or df.empty:
                errors[s] = err or "no price history"
            else:
                frames[s] = df
    return frames, errors


def search(query: str, limit: int = 8) -> list[dict]:
    raw = _get(SEARCH_URL, {"q": query, "quotesCount": limit, "newsCount": 0}, timeout=6.0)
    out = []
    for q in json.loads(raw).get("quotes", []):
        if q.get("quoteType") not in ("EQUITY", "ETF"):
            continue
        out.append({
            "symbol": q.get("symbol"),
            "name": q.get("shortname") or q.get("longname") or "",
            "exchange": q.get("exchDisp") or q.get("exchange") or "",
            "type": q.get("quoteType"),
            "sector": q.get("sectorDisp") or q.get("sector") or "",
        })
    return out
