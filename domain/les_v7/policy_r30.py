"""Ordinary TWSE ELEC only. The lower threshold is not an alternative to verification."""
from domain.les_v7.policy_r29 import apply_verified_starter, starter_policy as predecessor

BASELINE_VERSION = "V7_RULE_BASED_BASELINE_R30"
AVAILABLE_AT = "2026-11-20T11:50:23Z"
DAILY_ACTIVATED_AT = "2026-11-20T11:56:19Z"  # After the 436-name replay and release regressions.


def starter_policy():
    return dict(predecessor(), version="V7_VERIFIED_TACTICAL_STARTER_R30", starter_minimum=45.)


def apply_starter(calc):
    return apply_verified_starter(calc, starter_policy(), "r30_starter")
