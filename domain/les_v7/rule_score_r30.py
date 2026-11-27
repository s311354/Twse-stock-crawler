"""Frozen R30 factor: distinguish an observed RSI recovery from its one-day speed.

R29 uses the same one-session RSI change for both direction and recovery.
After a drawdown, a recent reclaim that has not rolled over may persist even
as that change slows. This is partial evidence within the existing recovery
slot, not a second direction award, an admission rule, or a fill.
"""
from collections.abc import Mapping
from math import fsum

from domain.les_v7.contracts import identity
from domain.les_v7.rule_score_r29 import score_factors_r29, score_policy as predecessor_policy
from domain.strategies.low_entry_v6_hybrid import _Facts


VERSION = "V7_OBSERVED_RSI_RECLAIM_RESEARCH_R30"
_REQUIRED = ("history_ready", "rsi_cross40", "drawdown60", "rsi14", "rsi_change")


def score_policy():
    return dict(predecessor_policy(), version=VERSION, rsi_reclaim=dict(
        slot="momentum:rsi_recovery", minimum_drawdown=.06, reclaim_level=40.,
        lookback_previous_bars=5, full_distance=5., max_rsi=55., minimum_rsi_change=0.,
        max_fraction=.5, aggregation="MAX_NOT_ADD", performance_validated=False))


def score_factors_r30(features, selection, plan, native_features, *, config, policy, legacy_resilience=False):
    fixed = score_policy()
    if not isinstance(policy, Mapping) or identity(policy.get("score_policy", policy)) != identity(fixed):
        raise ValueError("V7_R30_SCORE_POLICY_MISMATCH")
    result = score_factors_r29(features, selection, plan, native_features, config=config,
                               policy=predecessor_policy(), legacy_resilience=legacy_resilience)
    ledger = result["score_evidence"]
    ledger["policy_version"] = VERSION
    if selection.context not in {"REVERSAL", "TREND_PULLBACK", "NO_CLEAR_CONTEXT"}:
        return result
    rule = fixed["rsi_reclaim"]
    row = next(c for c in ledger["conditions"] if c["id"] == rule["slot"])
    facts = _Facts(features)
    if not row["observed"] or facts.b("history_ready") is not True or facts.b("rsi_cross40") is not True:
        return result
    drawdown, rsi, change = (facts.n(k) for k in ("drawdown60", "rsi14", "rsi_change"))
    if (drawdown is None or rsi is None or change is None or
            not (-1 < drawdown <= -rule["minimum_drawdown"] and rule["reclaim_level"] < rsi <= rule["max_rsi"]
                 and change >= rule["minimum_rsi_change"])):
        return result
    fraction = rule["max_fraction"] * min(1., (rsi - rule["reclaim_level"]) / rule["full_distance"])
    if fraction <= row["fraction"]:
        return result
    row["sources"].append(dict(kind=VERSION, previous_fraction=row["fraction"], alternative_fraction=fraction,
        operands=dict(history_ready=True, rsi_cross40=True, drawdown60=drawdown, rsi14=rsi, rsi_change=change)))
    row.update(rule=VERSION, fraction=fraction, earned_points=row["weight"] * fraction,
               additional_dependencies=list(dict.fromkeys((*row.get("additional_dependencies", ()), *_REQUIRED))))
    earned = fsum(c["earned_points"] for c in ledger["conditions"] if c["group"] == "momentum")
    ledger["components"]["momentum"]["earned_points"] = result["factor_budgets"]["momentum"]["earned"] = earned
    raw = fsum(c["earned_points"] for c in ledger["conditions"])
    ledger.update(formal_score=raw, earned_points=raw)
    return result
