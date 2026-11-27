"""Partial structural credit for a *second* test of a previously confirmed floor.

A held retest need not produce another distinct pivot. It is not a new setup,
an execution trigger, a second award for a higher low, or proof of a bottom.
"""
from collections.abc import Mapping
from math import fsum

from domain.les_v7.contracts import identity
from domain.les_v7.rule_score_r28 import score_factors_r28, score_policy as predecessor_policy
from domain.strategies.low_entry_v6_hybrid import _Facts


VERSION = "V7_OBSERVED_FLOOR_RETEST_R29"
_FLAGS = ("history_ready", "market_ready", "support_intact", "no_new_low2")
_NUMBERS = ("drawdown60", "swing_low_confirmation_age", "support", "swing_low", "atr14", "low", "close")


def score_policy():
    return dict(predecessor_policy(), version=VERSION, floor_retest=dict(
        minimum_drawdown=.06, min_confirmation_age=1, max_confirmation_age=20,
        touch_radius_atr=.5, full_rebound_atr=1., max_fraction=.5,
        slot="structure:low_structure", aggregation="MAX_NOT_ADD",
        performance_validated=False))


def _retest(f, rule):
    if not all(f.b(k) is True for k in _FLAGS):
        return None
    values = {k: f.n(k) for k in _NUMBERS}
    if any(v is None for v in values.values()):
        return None
    dd, age, support, pivot, atr, low, close = (values[k] for k in _NUMBERS)
    if (not -1 < dd <= -rule["minimum_drawdown"] or not float(age).is_integer()
            or not rule["min_confirmation_age"] <= age <= rule["max_confirmation_age"]
            or not (atr > 0 and support == pivot and 0 < support <= low < close)):
        return None
    proximity = max(0., 1. - (low - support) / atr / rule["touch_radius_atr"])
    rebound = min(1., (close - low) / atr / rule["full_rebound_atr"])
    return dict(operands=dict(values, **{k: f.b(k) for k in _FLAGS}),
                proximity=proximity, rebound=rebound,
                fraction=rule["max_fraction"] * proximity * rebound)


def score_factors_r29(features, selection, plan, native_features, *, config, policy, legacy_resilience=False):
    fixed = score_policy()
    if not isinstance(policy, Mapping) or identity(policy.get("score_policy", policy)) != identity(fixed):
        raise ValueError("V7_R29_SCORE_POLICY_MISMATCH")
    result = score_factors_r28(features, selection, plan, native_features, config=config,
                               policy=predecessor_policy(), legacy_resilience=legacy_resilience)
    ledger = result["score_evidence"]
    ledger["policy_version"] = VERSION
    if selection.context not in {"REVERSAL", "TREND_PULLBACK", "NO_CLEAR_CONTEXT"}:
        return result  # Continuation's low_structure slot measures a different base.
    rule = fixed["floor_retest"]
    row = next(c for c in ledger["conditions"] if c["id"] == rule["slot"])
    if not row["observed"]:
        return result  # Do not silently replace unavailable source coverage.
    evidence = _retest(_Facts(features), rule)
    if not evidence or evidence["fraction"] <= row["fraction"]:
        return result
    row["sources"].append(dict(kind=VERSION, previous_fraction=row["fraction"], **evidence))
    row.update(rule=VERSION, fraction=evidence["fraction"], earned_points=row["weight"] * evidence["fraction"],
               additional_dependencies=list(dict.fromkeys((*row.get("additional_dependencies", ()), *_FLAGS, *_NUMBERS))))
    earned = fsum(c["earned_points"] for c in ledger["conditions"] if c["group"] == "structure")
    ledger["components"]["structure"]["earned_points"] = result["factor_budgets"]["structure"]["earned"] = earned
    raw = fsum(c["earned_points"] for c in ledger["conditions"])
    ledger.update(formal_score=raw, earned_points=raw)
    return result
