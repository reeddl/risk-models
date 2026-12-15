"""The web app's limit settings: defaults, checks, and that a run honours them."""
import json
import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "api"))

from _lib import engine, limits  # noqa: E402

POSITIONS = [{"ticker": t, "value": v} for t, v in
             [("AAA", 60000), ("BBB", 55000), ("CCC", 40000), ("DDD", 35000), ("EEE", -20000)]]


def _ui_fields():
    with open(os.path.join(ROOT, "web", "lib", "limit-settings.json")) as f:
        return {fld["key"]: fld for g in json.load(f)["groups"] for fld in g["fields"]}


def test_ui_matches_server_spec():
    ui = _ui_fields()
    assert set(ui) == set(limits.SPEC)
    for key, spec in limits.SPEC.items():
        f = ui[key]
        assert f["default"] == pytest.approx(spec[0]) if not isinstance(spec[0], str) else f["default"] == spec[0]
        if len(spec) == 2:
            assert list(f["choices"]) == list(spec[1])
        else:
            assert (f["min"], f["max"]) == pytest.approx((spec[1], spec[2]))
            assert f["min"] <= f["default"] <= f["max"]


def test_defaults_are_the_model_defaults():
    d = limits.DEFAULTS
    assert d["var_limit"] == 0.02 and d["var_watch"] == 0.7 and d["var_alert"] == 0.8
    assert d["stress_max_loss"] == 0.10 and d["liq_participation"] == 0.20
    assert d["liq_horizon_days"] == 5 and d["liq_min_share"] == 0.80


def test_resolve_checks_ranges():
    assert limits.resolve(None) == limits.DEFAULTS
    assert limits.resolve({"unknown": 3, "var_limit": ""}) == limits.DEFAULTS
    assert limits.resolve({"liq_horizon_days": "10"})["liq_horizon_days"] == 10
    with pytest.raises(limits.LimitError):
        limits.resolve({"var_limit": 0.5})
    with pytest.raises(limits.LimitError):
        limits.resolve({"var_watch": 0.9, "var_alert": 0.8})
    with pytest.raises(limits.LimitError):
        limits.resolve({"var_basis": "best"})


def test_run_unchanged_without_settings():
    a = engine.run(POSITIONS, demo=True)
    b = engine.run(POSITIONS, demo=True, limits={})
    assert a["summary"] == b["summary"] and a["alerts"] == b["alerts"]
    assert a["limits"] == limits.DEFAULTS


def test_run_uses_settings():
    base = engine.run(POSITIONS, demo=True)
    tight = engine.run(POSITIONS, demo=True, limits={"var_limit": 0.0025, "stress_max_loss": 0.01,
                                                      "liq_participation": 0.01})
    s0, s1 = base["summary"], tight["summary"]
    assert s1["var_limit"] == 0.0025
    assert s1["var_utilization"] == pytest.approx(s0["var_utilization"] * 0.02 / 0.0025)
    assert s1["stress_utilization"] == pytest.approx(s0["stress_utilization"] * 10)
    assert s1["days_to_liquidate_90"] > s0["days_to_liquidate_90"]
    breached = {a["model"] for a in tight["alerts"] if a["severity"] == "breach"}
    assert {"VaR", "Stress"} <= breached
    loose = engine.run(POSITIONS, demo=True, limits={"var_confidence": 0.95})
    assert loose["summary"]["parametric_var_1d"] < s0["parametric_var_1d"]


def test_bad_setting_is_an_input_error():
    with pytest.raises(engine.InputError):
        engine.run(POSITIONS, demo=True, limits={"stress_max_loss": -1})
