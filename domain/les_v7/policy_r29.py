"""Production adoption of the paired starter experiment; not an order authority."""
from domain.les_v7.contracts import identity
from domain.les_v7.research_starter_r29 import assess_verified, policy as starter_policy, WARNING_KEYS

BASELINE_VERSION = "V7_RULE_BASED_BASELINE_R29"
AVAILABLE_AT = "2026-11-19T13:17:48Z"
DAILY_ACTIVATED_AT = "2026-11-19T13:27:03Z"  # Forward-only, ordinary TWSE ELEC daily.


def apply_starter(calc):
    """Use the tested economic decision, then bind the resulting TOTAL cap to admission."""
    return apply_verified_starter(calc, starter_policy(), "r29_starter")


def apply_verified_starter(calc, fixed, receipt_key, *, refine_verified=None):
    sizing = assess_verified(calc, score=calc["score"], decision=calc["decision"], input_errors=(), fixed=fixed,
                             refine_verified=refine_verified)
    route = calc["r19_route_evaluation"]
    route[receipt_key] = dict(policy_id=identity(fixed),
        eligible_before_score=sizing["eligible_before_score"], native_cap=sizing["native_cap"],
        total_cap=sizing["research_cap"], warnings_to_size=sizing["transferred_warnings"])
    if not sizing["eligible_before_score"]:
        return calc
    base = calc["entry_admission"]
    admission = {k:v for k,v in base.items() if k != "assessment_id"}
    admission[receipt_key + "_sizing"] = route[receipt_key]
    admission.update(source_assessment_id=base["assessment_id"],
                     tactical_total_cap=sizing["research_cap"], small_total_cap=sizing["research_cap"])
    calc["entry_admission"] = dict(admission, assessment_id=identity(admission))
    penalties = {k:v for k,v in calc["penalties"].items() if k not in WARNING_KEYS}
    calc.update(score=sizing["score"], decision=sizing["decision"], penalties=penalties)
    route["tactical"].update(score=sizing["score"], small_eligible=sizing["decision"] == "BUY_SMALL",
                             penalties=penalties)
    return calc
