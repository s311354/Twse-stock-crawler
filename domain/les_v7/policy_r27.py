"""Evidence-scoped review candidate; no changes to risk budgets or thresholds."""

BASELINE_VERSION = "V7_RULE_BASED_BASELINE_R27"
DECISION_VERSION = "RULE_BASED_STABILIZATION_EVIDENCE_R27"
AVAILABLE_AT = "2026-11-18T10:02:00Z"


def review_policy():
    return dict(version="R27_SCOPED_EVIDENCE",
        veto_evidence="ALL_LEGACY_PREDICATES_RESOLVED_WITH_THREE_VALUED_LOGIC",
        valuation="VERIFIED_NONPOSITIVE_PREMISE_IS_BLOCKED_NOT_MISSING",
        score="BOUNDED_PULLBACK_EMA5_RECOVERY_WITH_CONFIRMED_HOLD",
        trade_controls="UNCHANGED_R26", performance_validated=False)
