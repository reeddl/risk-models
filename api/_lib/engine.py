"""Runs the repo's risk models on one portfolio for the web app.

The full fundamental factor model (``riskmodels.factor_model.FactorModel``) needs a whole
universe with point-in-time fundamentals, which is too much to build inside one web
request. So the app builds a *returns-based* factor model instead: each holding's daily
returns are regressed on ETF factor proxies (market, sector, size, value, momentum,
quality). Factor names match the fundamental model's, so the repo's own VaR, liquidity and
stress code runs on it unchanged. The response says so (``model`` block), and in demo mode
the prices are synthetic.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import limits as limit_settings
from . import paths  # noqa: F401
from riskmodels.core.covariance import ewma_weights, nearest_psd
from riskmodels.factor_model.risk import RiskModel
from riskmodels.liquidity import LiquidityModel
from riskmodels.stress import StressTester
from riskmodels.var import check_var_limits, parametric_var, scenario_weighting, tail_estimate
from riskmodels.var.limits import limit_var

TRADING_DAYS = 252
HALF_LIFE = 126          # days, for betas, factor covariance and specific risk
MIN_OBS = 120            # days of returns a holding needs

STYLE_PROXIES = {        # factor -> (long ETF, short ETF)
    "size": ("SPY", "IWM"),        # large minus small, so + = large cap
    "value": ("IWD", "IWF"),       # Russell 1000 value minus growth
    "momentum": ("MTUM", "SPY"),
    "quality": ("QUAL", "SPY"),
}
SECTORS = {              # sector ETF -> (display sector, Fama-French 12 industry used by the stress library)
    "XLK": ("Technology", "BusEq"),
    "XLF": ("Financials", "Money"),
    "XLE": ("Energy", "Enrgy"),
    "XLV": ("Health Care", "Hlth"),
    "XLU": ("Utilities", "Utils"),
    "XLY": ("Consumer Discretionary", "Shops"),
    "XLP": ("Consumer Staples", "NoDur"),
    "XLI": ("Industrials", "Manuf"),
    "XLB": ("Materials", "Chems"),
    "XLC": ("Communication Services", "Telcm"),
    "XLRE": ("Real Estate", "Other"),
}
SECTOR_ALIASES = {
    "technology": "XLK", "information technology": "XLK",
    "financial services": "XLF", "financials": "XLF", "financial": "XLF",
    "energy": "XLE", "healthcare": "XLV", "health care": "XLV", "utilities": "XLU",
    "consumer cyclical": "XLY", "consumer discretionary": "XLY",
    "consumer defensive": "XLP", "consumer staples": "XLP", "industrials": "XLI",
    "basic materials": "XLB", "materials": "XLB", "communication services": "XLC",
    "communication": "XLC", "real estate": "XLRE",
}
PROXY_SYMBOLS = sorted({"SPY", *[s for pair in STYLE_PROXIES.values() for s in pair], *SECTORS})


class InputError(ValueError):
    """Something about the portfolio the user can fix."""


# ---------------------------------------------------------------- data

def returns_from_frames(frames: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Daily total returns, closes and dollar volume aligned on SPY's trading days."""
    spy = frames["SPY"]
    idx = spy.index
    rets = pd.DataFrame({s: f["adjclose"].reindex(idx).pct_change(fill_method=None) for s, f in frames.items()})
    close = pd.DataFrame({s: f["close"].reindex(idx) for s, f in frames.items()})
    dvol = pd.DataFrame({s: (f["close"] * f["volume"]).reindex(idx) for s, f in frames.items()})
    return rets.iloc[1:], close, dvol


def factor_returns(rets: pd.DataFrame) -> pd.DataFrame:
    f = {"market": rets["SPY"]}
    for name, (a, b) in STYLE_PROXIES.items():
        f[name] = rets[a] - rets[b]
    for etf, (_, ind) in SECTORS.items():
        f[f"industry:{ind}"] = rets[etf] - rets["SPY"]
    return pd.DataFrame(f).dropna()


def synthetic_frames(tickers, sectors: dict, seed: int = 11, n_days: int = 800) -> dict:
    """Price frames with a known factor structure, for demo mode and tests."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_days)
    vol = {"market": 0.17, "size": 0.06, "value": 0.07, "momentum": 0.08, "quality": 0.05}
    fac = {k: rng.standard_t(5, n_days) * v / math.sqrt(TRADING_DAYS) * math.sqrt(3 / 5) for k, v in vol.items()}
    sect = {e: rng.normal(0, 0.10 / math.sqrt(TRADING_DAYS), n_days) for e in SECTORS}
    r = {"SPY": fac["market"]}
    r["IWM"] = fac["market"] * 1.15 - fac["size"]
    r["IWF"] = fac["market"] - fac["value"] / 2
    r["IWD"] = fac["market"] + fac["value"] / 2
    r["MTUM"] = fac["market"] + fac["momentum"]
    r["QUAL"] = fac["market"] + fac["quality"]
    for e in SECTORS:
        r[e] = fac["market"] + sect[e]
    etfs = list(SECTORS)
    for i, t in enumerate(tickers):
        e = SECTOR_ALIASES.get((sectors.get(t) or "").lower()) or etfs[i % len(etfs)]
        beta = rng.uniform(0.7, 1.4)
        st = {k: rng.normal(0, 0.4) for k in ("size", "value", "momentum", "quality")}
        spec = rng.uniform(0.15, 0.40) / math.sqrt(TRADING_DAYS)
        r[t] = (beta * fac["market"] + sect[e] + sum(st[k] * fac[k] for k in st)
                + rng.standard_t(4, n_days) * spec * math.sqrt(0.5))
    frames = {}
    for s, x in r.items():
        px = 100 * np.cumprod(1 + np.asarray(x))
        volu = rng.lognormal(math.log(3e6 if s in PROXY_SYMBOLS else rng.uniform(2e5, 2e7)), 0.3, n_days)
        frames[s] = pd.DataFrame({"close": px, "adjclose": px, "volume": volu}, index=idx)
    return frames


# ---------------------------------------------------------------- risk model

def _wls(y: np.ndarray, X: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sw = np.sqrt(w)[:, None]
    A = np.column_stack([np.ones(len(y)), X])
    coef, *_ = np.linalg.lstsq(A * sw, y * sw[:, 0], rcond=None)
    return coef, y - A @ coef


def pick_sector(resid: pd.Series, F: pd.DataFrame, hint: str | None) -> str:
    """Sector ETF for a holding: the hint if it names a sector, else best residual fit."""
    if hint:
        e = SECTOR_ALIASES.get(hint.strip().lower())
        if e:
            return e
    best, best_c = "XLK", -np.inf
    for e, (_, ind) in SECTORS.items():
        c = resid.corr(F[f"industry:{ind}"])
        if np.isfinite(c) and c > best_c:
            best, best_c = e, c
    return best


def build_risk_model(rets: pd.DataFrame, holdings: list[str], hints: dict) -> tuple[RiskModel, dict, pd.DataFrame]:
    F = factor_returns(rets).iloc[-2 * TRADING_DAYS:]
    styles = list(STYLE_PROXIES)
    factors = ["market", *[f"industry:{ind}" for _, ind in SECTORS.values()], *styles]
    X = pd.DataFrame(0.0, index=pd.Index(holdings, name="asset"), columns=factors)
    spec = pd.Series(np.nan, index=X.index)
    meta = {}
    for t in holdings:
        y = rets[t].reindex(F.index)
        ok = y.notna()
        if ok.sum() < MIN_OBS:
            raise InputError(f"{t} has only {int(ok.sum())} days of prices; it needs at least {MIN_OBS}.")
        y, Ft = y[ok], F[ok]
        w = ewma_weights(len(y), HALF_LIFE)
        # market-only fit first, to choose a sector from what's left
        _, r0 = _wls(y.to_numpy(), Ft[["market"]].to_numpy(), w)
        etf = pick_sector(pd.Series(r0, index=y.index), Ft, hints.get(t))
        ind = f"industry:{SECTORS[etf][1]}"
        cols = ["market", ind, *styles]
        coef, resid = _wls(y.to_numpy(), Ft[cols].to_numpy(), w)
        X.loc[t, cols] = coef[1:]
        spec[t] = float(np.sum(w * resid ** 2) / np.sum(w)) * TRADING_DAYS
        fitted_var = float(np.var(y.to_numpy() - resid))
        meta[t] = {"sector": SECTORS[etf][0], "sector_etf": etf, "days": int(len(y)),
                   "r2": fitted_var / float(np.var(y.to_numpy())) if np.var(y.to_numpy()) > 0 else None}
    w = ewma_weights(len(F), HALF_LIFE)
    Fc = F[factors].to_numpy()
    Fc = Fc - (w[:, None] * Fc).sum(axis=0)
    cov = (Fc * w[:, None]).T @ Fc * TRADING_DAYS
    cov = nearest_psd(cov)
    Fcov = pd.DataFrame(cov, index=factors, columns=factors)
    rm = RiskModel(as_of=F.index[-1], exposures=X, factor_covariance=Fcov,
                   specific_variance=spec, specific_variance_raw=spec)
    return rm, meta, F


# ---------------------------------------------------------------- run

def _f(x):
    """JSON-safe float."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _records(df: pd.DataFrame, index_name: str) -> list[dict]:
    out = []
    for k, row in df.iterrows():
        rec = {index_name: str(k)}
        for c, v in row.items():
            rec[str(c)] = _f(v) if isinstance(v, (int, float, np.floating, np.integer)) else (None if v is None or (isinstance(v, float) and math.isnan(v)) else str(v))
        out.append(rec)
    return out


def parse_positions(positions: list[dict]) -> tuple[dict, dict]:
    """-> ({ticker: {"shares"|"value": x}}, {ticker: sector hint}). Duplicates are summed."""
    book, hints = {}, {}
    for p in positions or []:
        t = str(p.get("ticker") or "").strip().upper().replace(" ", "")
        if not t:
            continue
        if len(t) > 15:
            raise InputError(f"'{t[:20]}' doesn't look like a ticker.")
        shares, value = p.get("shares"), p.get("value")
        entry = book.setdefault(t, {"shares": 0.0, "value": 0.0})
        if shares not in (None, ""):
            entry["shares"] += float(shares)
        elif value not in (None, ""):
            entry["value"] += float(value)
        else:
            raise InputError(f"{t} needs a share count or a market value.")
        if p.get("sector"):
            hints[t] = str(p["sector"])
    book = {t: e for t, e in book.items() if e["shares"] or e["value"]}
    if not book:
        raise InputError("Add at least one position with a non-zero size.")
    if len(book) > 60:
        raise InputError("The app takes up to 60 positions per run.")
    return book, hints


def run(positions: list[dict], nav: float | None = None, demo: bool = False, fetch=None,
        limits: dict | None = None) -> dict:
    """``limits`` overrides the models' default limits and thresholds (see ``limits.SPEC``)."""
    book, hints = parse_positions(positions)
    try:
        lim = limit_settings.resolve(limits)
    except limit_settings.LimitError as e:
        raise InputError(f"Limit settings: {e}") from None
    vc, lc, sc = limit_settings.configs(lim)
    tickers = list(book)
    if demo:
        frames, errors = synthetic_frames(tickers, hints), {}
    else:
        frames, errors = fetch(tickers + PROXY_SYMBOLS)
        missing_proxies = [s for s in PROXY_SYMBOLS if s not in frames]
        if missing_proxies:
            raise RuntimeError(f"couldn't load factor ETF prices ({', '.join(missing_proxies[:5])}): "
                               f"{errors.get(missing_proxies[0], '')}")
    bad = [t for t in tickers if t not in frames]
    if bad:
        raise InputError("No price history for " + ", ".join(bad) + ". Check the ticker symbols.")

    rets, close, dvol = returns_from_frames(frames)
    last_px = close[tickers].ffill().iloc[-1]
    values = pd.Series({t: (e["shares"] * last_px[t] if e["shares"] else 0.0) + e["value"] for t, e in book.items()})
    long_v, short_v = float(values[values > 0].sum()), float(-values[values < 0].sum())
    if nav is None or not nav or nav <= 0:
        nav = long_v if long_v > 0 else short_v
    w = values / nav

    rm, meta, F = build_risk_model(rets, tickers, hints)
    sector = pd.Series({t: meta[t]["sector"] for t in tickers})
    decomp = rm.portfolio_risk(w)

    # VaR / CVaR: the repo's parametric VaR on this risk model, and EWMA historical simulation
    par = parametric_var(rm, w, vc)
    R = rets[tickers].iloc[-vc.history_days:]
    R = R.apply(lambda col: col.fillna(F["market"].reindex(R.index).fillna(0) * rm.exposures.loc[col.name, "market"]))
    raw_pnl = (R * w).sum(axis=1)
    probs, scale = scenario_weighting(raw_pnl, vc)
    hist = tail_estimate(raw_pnl * scale, vc.tail_probability, probs)
    h = vc.horizon_scale
    vsum = {
        "confidence": vc.confidence, "parametric_var_1d": par.var, "parametric_cvar_1d": par.cvar,
        "historical_var_1d": hist.var, "historical_cvar_1d": hist.cvar,
        "parametric_var_10d": par.var * h, "historical_cvar_10d": hist.cvar * h,
        "method_gap": (hist.var - par.var) / par.var if par.var > 0 else None,
        "n_scenarios": hist.n_scenarios, "var_limit": vc.limits.var_limit,
    }
    vsum["var_utilization"] = limit_var(vsum, vc.limits) / vc.limits.var_limit
    var_alerts = check_var_limits(vsum, vc)

    # liquidity
    adv = dvol[tickers].iloc[-20:].median()
    liq = LiquidityModel(lc).run(w, adv=adv, nav=nav, risk_model=rm, sector=sector)

    # stress
    st = StressTester(sc).run(w, rm, nav=nav, sector=sector)

    pnl_hist = (raw_pnl * scale).iloc[-TRADING_DAYS:]
    cum = (1 + raw_pnl.iloc[-TRADING_DAYS:]).cumprod() - 1
    counts, edges = np.histogram(pnl_hist.to_numpy(), bins=40)
    x = decomp.by_factor
    pos = decomp.by_position.join(pd.DataFrame(meta).T[["sector", "r2", "days"]])
    pos["value"] = values
    pos["price"] = last_px
    pos["beta"] = rm.exposures.loc[pos.index, "market"]
    pos["total_vol"] = rm.total_risk().reindex(pos.index)
    stress_rows = st.summary.reset_index()
    stress_rows = stress_rows[["scenario", "kind", "calibration", "horizon_days", "pnl", "factor_pnl",
                               "specific_stress", "long_pnl", "short_pnl", "worst_position"]]
    lib = {s.name: s.description for s in StressTester().library}

    alerts = []
    for rows, model in ((var_alerts, "VaR"), (liq.breaches.to_dict("records"), "Liquidity"),
                        (st.breaches.to_dict("records"), "Stress")):
        for r in rows:
            if r.get("kind") in ("approximate_scenarios", "dropped_shocks", "proxied_returns"):
                continue
            alerts.append({"model": model, "severity": r.get("severity"), "message": r.get("message")})

    return {
        "demo": demo,
        "as_of": str(rm.as_of.date()),
        "nav": nav,
        "model": {
            "kind": "demo (synthetic prices)" if demo else "returns-based factor model on ETF proxies",
            "note": ("Synthetic prices: these numbers are not about your portfolio."
                     if demo else
                     "Betas from 2 years of daily Yahoo Finance returns regressed on SPY, a sector ETF "
                     "and style spreads (SPY-IWM, IWD-IWF, MTUM-SPY, QUAL-SPY). This is a lighter model "
                     "than the repo's fundamental factor model; stress scenarios are approximate."),
            "factors": list(rm.factors),
        },
        "summary": {
            "gross": float(w.abs().sum()), "net": float(w.sum()),
            "long": long_v, "short": short_v, "n_positions": len(w),
            "vol_annual": decomp.total_risk, "factor_vol": decomp.factor_risk,
            "specific_vol": decomp.specific_risk,
            "factor_share": decomp.summary()["factor_share_of_variance"],
            "beta": float(x.loc["market", "exposure"]),
            **{k: _f(v) for k, v in vsum.items()},
            "worst_stress": stress_rows.iloc[0]["scenario"] if len(stress_rows) else None,
            "worst_stress_pnl": _f(stress_rows["pnl"].min()) if len(stress_rows) else None,
            "days_to_liquidate_90": _f(liq.summary["days_to_exit_90pct"]),
            "liquidatable_5d": _f(liq.summary.get("liquidatable_5d_gross")),
            "liquidatable_horizon": _f(liq.summary.get(f"liquidatable_{lim['liq_horizon_days']:g}d_gross")),
            "worst_stress_loss": _f(-stress_rows["pnl"].min()) if len(stress_rows) else None,
            "stress_utilization": (_f(-stress_rows["pnl"].min() / lim["stress_max_loss"])
                                   if len(stress_rows) else None),
        },
        "positions": _records(pos[["sector", "value", "weight", "price", "beta", "total_vol", "contribution",
                                   "pct_of_variance", "r2"]], "ticker"),
        "factors": _records(x[["group", "exposure", "volatility", "contribution", "pct_of_variance"]], "factor"),
        "groups": _records(decomp.by_group, "group"),
        "stress": [{**r, "description": lib.get(r["scenario"], "")} for r in _records(stress_rows.set_index("scenario"), "scenario")],
        "liquidity": _records(liq.positions[["value", "adv", "pct_adv", "days_to_liquidate", "bucket",
                                             "exit_cost"]], "ticker"),
        "liquidity_buckets": _records(liq.buckets, "bucket"),
        "alerts": alerts,
        "limits": lim,
        "charts": {
            "cumulative": [{"date": str(d.date()), "value": _f(v)} for d, v in cum.items()],
            "pnl_hist": {"counts": counts.tolist(), "edges": [_f(e) for e in edges],
                         "var": _f(-par.var), "hist_var": _f(-hist.var)},
        },
        "warnings": [f"{s}: {e}" for s, e in errors.items() if s in tickers],
    }
