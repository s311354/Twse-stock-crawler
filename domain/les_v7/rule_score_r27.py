"""Bounded trend-score alternative for support-holding pullbacks."""
from collections.abc import Mapping
from math import fsum

from domain.les_v7.contracts import identity
from domain.les_v7.rule_score_r25 import score_factors_r25, score_policy as prior_policy
from domain.strategies.low_entry_v6_hybrid import _Facts

VERSION = "V7_HELD_PULLBACK_RECOVERY_R27"


def score_policy():
    return dict(prior_policy(), version=VERSION,
        pullback_ema_alternative=dict(full_slope=.20, portion_of_ema_slot=.5,
            required="HELD_SUPPORT_NO_NEW_LOW_2_POSITIVE_CLV_COMPLETE_WINDOWS",
            aggregation="MAX_NOT_ADD", missing_policy="KEEP_OLD_SCORE_AND_COVERAGE"))


def score_factors_r27(features, selection, plan, native_features, *, config, policy, legacy_resilience=False):
    fixed = score_policy()
    if not isinstance(policy, Mapping) or identity(policy.get("score_policy", policy)) != identity(fixed):
        raise ValueError("V7_R27_SCORE_POLICY_MISMATCH")
    result = score_factors_r25(features, selection, plan, native_features,
        config=config, policy=prior_policy(), legacy_resilience=legacy_resilience)
    e = result["score_evidence"]
    e["policy_version"] = VERSION
    f = _Facts(features)
    required = ("history_ready", "market_ready", "support_intact", "no_new_low2")
    prices = ("support", "low", "close")
    clv, slope = f.n("clv"), f.n("ema5_slope")
    if (selection.context != "TREND_PULLBACK" or any(f.b(k) is not True for k in required)
            or f.compare(prices, lambda s, l, c: 0 < s <= l < c) is not True
            or clv is None or not 0 < clv <= 1 or slope is None or slope <= 0):
        return result
    row = next(c for c in e["conditions"] if c["id"] == "trend:ema_progress")
    if not row["observed"]:
        return result
    curve = fixed["pullback_ema_alternative"]
    candidate = curve["portion_of_ema_slot"] * min(1., slope / curve["full_slope"])
    if candidate <= row["fraction"]:
        return result
    audit = dict(kind=VERSION, prior_fraction=row["fraction"], alternative_fraction=candidate,
        operands={k: f.b(k) for k in required} | {k:f.n(k) for k in (*prices, "clv", "ema5_slope")})
    row.update(rule=VERSION, fraction=candidate, earned_points=candidate * row["weight"],
        sources=[*row["sources"], audit], additional_dependencies=[*required, *prices, "clv", "ema5_slope"])
    trend = fsum(c["earned_points"] for c in e["conditions"] if c["group"] == "trend")
    e["components"]["trend"]["earned_points"] = result["factor_budgets"]["trend"]["earned"] = trend
    raw = fsum(c["earned_points"] for c in e["conditions"])
    e.update(formal_score=raw, earned_points=raw)
    return result
