"""Forward-only bounded pullback entries and native small fourth-slot allocation.

Explicit uncalibrated policy assumptions; not a fitted forecast or profit claim.
R25 archives, core BUY economics, source checks and loss budgets stay intact.
"""
BASELINE_VERSION = "V7_RULE_BASED_BASELINE_R26"
DECISION_VERSION = "RULE_BASED_BOUNDED_PULLBACK_STARTER_R26"
AVAILABLE_AT = "2026-10-30T07:34:35Z"
DAILY_ACTIVATED_AT = "2026-10-30T07:46:37Z"  # After 65 native and 72 Bank checks; forward only.
STARTER_REASON = "R26_NATIVE_TACTICAL_OPEN_SLOT"


def entry_policy():
    return dict(version="BOUNDED_PULLBACK_ENTRY_R26", available_at=AVAILABLE_AT,
        lower_extension_atr=.5, minimum_stop_buffer_atr=.5, upper_extension_atr=.25,
        lower_scope="STRUCTURAL_CONDITIONAL_BAND_ONLY",
        tactical_minimum_net_rr=1., tactical_maximum_stop_atr=2.5,
        core_risk="UNCHANGED_R25", stop_target="UNCHANGED_SOURCE_STRUCTURES",
        selection="CONTIGUOUS_LEGAL_PASS_PREFIX", performance_validated=False,
        future_prices_used=False)


def starter_policy():
    return dict(version=STARTER_REASON, maximum_weight=.025,
        scope="THREE_HOLDINGS_ONE_NEW_SMALL_STARTER_NO_ROTATION",
        authorization="NATIVE_V7_ACCOUNT_QUOTA_AND_R18_ADMISSION_REQUIRED",
        valuation="COMPLETE_SOURCED_NATIVE_TACTICAL_GRADE_REQUIRED",
        long_horizon_cer="RETAIN_DIAGNOSTIC_NOT_SMALL_STARTER_VETO",
        minimum_confidence=.65, portfolio_cer_improvement_claimed=False,
        cash_concentration_risk_caps="UNCHANGED", performance_validated=False)
