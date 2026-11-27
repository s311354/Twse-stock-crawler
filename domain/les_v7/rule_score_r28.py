"""Versioned recovery rules; preserve the 100-point ledger and native hard gates."""
from collections.abc import Mapping
from math import fsum

from domain.les_v7.contracts import identity
from domain.les_v7.rule_score_r27 import score_factors_r27, score_policy as prior_policy
from domain.strategies.low_entry_v6_hybrid import _Facts

BASELINE_VERSION = "V7_RULE_BASED_BASELINE_R28"
AVAILABLE_AT = "2026-11-18T11:00:00Z"
DAILY_ACTIVATED_AT = "2026-11-18T22:58:43Z"  # Forward-only release after the 436-stock comparison and regression.
VERSION = "V7_CONFIRMED_FLOOR_RECLAIM_R28"


def score_policy():
    return dict(prior_policy(), version=VERSION,
        reclaim=dict(max_fraction=.5, minimum_drawdown=.06, pool="MAX_WITH_EXISTING_LOW_STRUCTURE",
                     confirmation="CONFIRMED_UNDERCUT_RECLAIM_ABOVE_PREVIOUS_SWING_LOW_POSITIVE_CLV"))


def applied_penalties(nominal, *, raw, small_minimum):
    # Taper below the first possible entry threshold only. A missing score
    # stays missing; a genuinely zero score stays zero. No extra entry route.
    scale = 1. if raw is None else min(1., max(0., raw / small_minimum))
    return {reason: points * scale for reason, points in nominal.items()}


def score_factors_r28(features, selection, plan, native_features, *, config, policy, legacy_resilience=False):
    fixed = score_policy()
    if not isinstance(policy, Mapping) or identity(policy.get("score_policy", policy)) != identity(fixed):
        raise ValueError("V7_R28_SCORE_POLICY_MISMATCH")
    result = score_factors_r27(features, selection, plan, native_features, config=config,
        policy=prior_policy(), legacy_resilience=legacy_resilience)
    ledger = result["score_evidence"]
    ledger["policy_version"] = VERSION
    facts = _Facts(features)
    flags = ("history_ready", "market_ready", "undercut_reclaim")
    numbers = ("drawdown60", "clv", "previous_swing_low", "swing_low", "low", "close")
    if (selection.context not in {"REVERSAL", "NO_CLEAR_CONTEXT"}
            or not all(facts.b(k) is True for k in flags)
            or facts.compare(numbers, lambda dd, clv, old, new, low, close:
                -1 < dd <= -fixed["reclaim"]["minimum_drawdown"] and 0 < clv <= 1
                and 0 < new < old < close and new <= low < close) is not True):
        return result
    row = next(c for c in ledger["conditions"] if c["id"] == "structure:low_structure")
    credit = fixed["reclaim"]["max_fraction"] * facts.n("clv")
    if not row["observed"] or credit <= row["fraction"]:
        return result
    row["sources"].append(dict(kind=VERSION, previous_fraction=row["fraction"], alternative_fraction=credit,
        operands={k: facts.n(k) for k in numbers} | {k: facts.b(k) for k in flags}))
    row.update(rule=VERSION, additional_dependencies=[*flags, *numbers], fraction=credit,
               earned_points=credit * row["weight"])
    earned = fsum(c["earned_points"] for c in ledger["conditions"] if c["group"] == "structure")
    ledger["components"]["structure"]["earned_points"] = result["factor_budgets"]["structure"]["earned"] = earned
    raw = fsum(c["earned_points"] for c in ledger["conditions"])
    ledger.update(formal_score=raw, earned_points=raw)
    return result
