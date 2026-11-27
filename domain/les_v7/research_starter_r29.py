"""Offline-only experiment. This receipt cannot authorize PAE or an order."""
from math import isfinite

from domain.les_v7.routing_r15 import _score


VERSION = "R29_TACTICAL_WARNINGS_TO_SIZE_RESEARCH_1"
WARNING_KEYS = frozenset(("RISK_OFF", "R19_VALUATION_PRICE_WARNING", "R19_BEAR_SCENARIO_WARNING"))


def policy():
    return dict(version=VERSION, starter_minimum=55., risk_off_size_multiplier=.5,
                warnings_to_size=sorted(WARNING_KEYS), valuation_cap="KEEP_NATIVE_TACTICAL_CAP",
                core="UNCHANGED", order_authority=False)


def assess(calc, *, score, decision, input_errors):
    """Change warning treatment only for an already verified native starter route."""
    return assess_verified(calc, score=score, decision=decision, input_errors=input_errors, fixed=policy())


def assess_verified(calc, *, score, decision, input_errors, fixed, refine_verified=None):
    route, admission = calc["r19_route_evaluation"], calc["entry_admission"]
    result = dict(score=score, decision=decision, eligible_before_score=False,
                  native_cap=None, research_cap=None, transferred_warnings={})
    if (input_errors or decision not in {"ARMED", "WATCH", "AVOID", "BUY_SMALL"}
            or route["selected_route"] != "TACTICAL" or route["source_state"] != "VERIFIED"
            or route["plan_state"] != "READY" or route["source_unknowns"] or calc["technical_vetoes"]
            or admission["state"] != "ALLOWED" or admission["tactical_small_allowed"] is not True
            or admission["tactical_grade"]["state"] not in {"ALLOWED", "ALLOWED_WITH_WARNING"}):
        return result
    cap = admission["tactical_total_cap"]
    if type(cap) not in (float, int) or not isfinite(cap) or not 0 < cap <= 1:
        raise ValueError("R29_INVALID_VERIFIED_TACTICAL_CAP")
    if refine_verified is not None:
        refine_verified()
    applied = route["tactical"]["penalties"]
    # An unrecognized new deduction stays in the numerator; never silently waive it.
    score = _score(calc["score_evidence"], {k:v for k,v in applied.items() if k not in WARNING_KEYS})
    nominal = route["nominal_penalties"]["tactical"]
    return dict(score=score, decision="BUY_SMALL" if score["final_score"] >= fixed["starter_minimum"] else "AVOID",
                eligible_before_score=True, native_cap=cap,
                research_cap=cap * (fixed["risk_off_size_multiplier"] if "RISK_OFF" in nominal else 1.),
                transferred_warnings={k:v for k,v in nominal.items() if k in WARNING_KEYS})
