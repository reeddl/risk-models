"""Limit and threshold settings the web app lets people change.

Every setting is optional. Anything left out keeps the model's own default (the values in
``riskmodels.var.VaRLimits``, ``riskmodels.liquidity.LiquidityLimits`` and
``riskmodels.stress.StressLimits``), so a run with no settings is the same as before.

The allowed ranges here match the sliders in ``web/lib/limit-settings.json``; a test keeps
the two files in step.
"""
from __future__ import annotations

from . import paths  # noqa: F401
from riskmodels.liquidity import LiquidityConfig
from riskmodels.liquidity.config import LiquidityLimits
from riskmodels.stress import StressConfig
from riskmodels.stress.config import StressLimits
from riskmodels.var import VaRConfig
from riskmodels.var.config import VaRLimits

_V, _L, _S = VaRConfig(), LiquidityConfig(), StressConfig()
_LIQ_DAYS, _LIQ_SHARE = next(iter(_L.limits.min_liquidatable.items()))

# key -> (default, min, max) for numbers, or (default, choices) for a pick list.
SPEC: dict[str, tuple] = {
    "var_limit": (_V.limits.var_limit, 0.0025, 0.10),
    "var_confidence": (_V.confidence, (0.95, 0.975, 0.99, 0.995)),
    "var_basis": (_V.limits.limit_basis, ("parametric", "historical", "max")),
    "var_watch": (_V.limits.alert_levels["watch"], 0.30, 0.99),
    "var_alert": (_V.limits.alert_levels["alert"], 0.30, 0.99),
    "var_method_gap": (_V.limits.max_method_gap, 0.05, 1.00),
    "stress_max_loss": (_S.limits.max_loss, 0.01, 0.50),
    "stress_watch": (_S.limits.alert_levels["watch"], 0.30, 0.99),
    "stress_alert": (_S.limits.alert_levels["alert"], 0.30, 0.99),
    "liq_participation": (_L.participation, 0.01, 0.50),
    "liq_horizon_days": (_LIQ_DAYS, (1, 5, 10, 20)),
    "liq_min_share": (_LIQ_SHARE, 0.10, 1.00),
    "liq_max_position_adv": (_L.limits.max_position_adv, 0.10, 5.00),
    "liq_max_slow_share": (_L.limits.max_slow_share, 0.01, 0.50),
    "liq_watch": (_L.limits.alert_levels["watch"], 0.30, 0.99),
}
DEFAULTS = {k: v[0] for k, v in SPEC.items()}


class LimitError(ValueError):
    """A setting outside its allowed range."""


def resolve(overrides: dict | None) -> dict:
    """Defaults with ``overrides`` applied and checked. Unknown keys are ignored."""
    out = dict(DEFAULTS)
    for key, raw in (overrides or {}).items():
        if key not in SPEC or raw is None or raw == "":
            continue
        spec = SPEC[key]
        if len(spec) == 2:
            choices = spec[1]
            pick = raw
            if isinstance(choices[0], (int, float)):
                try:
                    pick = type(choices[0])(raw)
                except (TypeError, ValueError):
                    raise LimitError(f"{key} must be one of {', '.join(map(str, choices))}") from None
                pick = next((c for c in choices if abs(c - pick) < 1e-9), None)
            if pick not in choices:
                raise LimitError(f"{key} must be one of {', '.join(map(str, choices))}")
            out[key] = pick
            continue
        _, lo, hi = spec
        try:
            x = float(raw)
        except (TypeError, ValueError):
            raise LimitError(f"{key} must be a number") from None
        if not lo - 1e-9 <= x <= hi + 1e-9:
            raise LimitError(f"{key} must be between {lo:g} and {hi:g}, got {x:g}")
        out[key] = x
    for model in ("var", "stress"):
        if out[f"{model}_watch"] >= out[f"{model}_alert"]:
            raise LimitError(f"the {model} watch level must be below its alert level")
    return out


def configs(limits: dict) -> tuple[VaRConfig, LiquidityConfig, StressConfig]:
    """Model configs for a resolved settings dict (see :func:`resolve`)."""
    vc = VaRConfig(
        confidence=limits["var_confidence"],
        limits=VaRLimits(
            var_limit=limits["var_limit"],
            alert_levels={"watch": limits["var_watch"], "alert": limits["var_alert"]},
            limit_basis=limits["var_basis"],
            max_method_gap=limits["var_method_gap"],
        ),
    )
    lc = LiquidityConfig(
        participation=limits["liq_participation"],
        limits=LiquidityLimits(
            min_liquidatable={limits["liq_horizon_days"]: limits["liq_min_share"]},
            max_position_adv=limits["liq_max_position_adv"],
            max_slow_share=limits["liq_max_slow_share"],
            alert_levels={"watch": limits["liq_watch"]},
        ),
    )
    sc = StressConfig(
        limits=StressLimits(
            max_loss=limits["stress_max_loss"],
            alert_levels={"watch": limits["stress_watch"], "alert": limits["stress_alert"]},
        ),
    )
    return vc, lc, sc
