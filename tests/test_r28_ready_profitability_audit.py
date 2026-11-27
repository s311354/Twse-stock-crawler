"""Selection and binding tests for the report-only evidence audit."""
from copy import deepcopy

import pytest

from application.replay_contracts import digest
from examples.research.audit_r28_ready_profitability import bind_refs, cohort
from infrastructure.storage.report_evidence import SCHEMA


def row():
    return dict(symbol="TEST", has_plan=True, quality="PASS", daily_input_errors=[],
        gate_states={g: "PASS" for g in ("DATA_INTEGRITY", "TRADING_STATUS", "SAFETY", "STRESS_RISK", "VALUATION")},
        r28=dict(plan_state="READY", admission_state="ALLOWED", unknowns=[], vetoes=[], decision="AVOID",
                 score={"final_score": 0}))


def test_complete_cohort_is_selected_before_score_and_authorizes_nothing():
    a = row()
    assert cohort(a) == "VERIFIED_TACTICAL_ADMISSION"
    a["r28"]["score"]["final_score"] = 100
    assert cohort(a) == "VERIFIED_TACTICAL_ADMISSION"
    a["quality"] = "DATA_INSUFFICIENT"
    assert cohort(a) is None
    a["r28"].update(unknowns=["QUALITY"], admission_state="UNKNOWN")
    assert cohort(a) == "UNRESOLVED_QUALITY"
    a["r28"]["unknowns"].append("VALUATION")
    assert cohort(a) is None


@pytest.mark.parametrize("gate", ["SAFETY", "DATA_INTEGRITY", "TRADING_STATUS", "STRESS_RISK"])
@pytest.mark.parametrize("state", ["FAIL", "UNKNOWN"])
def test_uncleared_gate_not_treated_as_score_only(gate, state):
    a = row()
    a["gate_states"][gate] = state
    assert cohort(a) is None


@pytest.mark.parametrize("change", [
    {"plan_state": "UNKNOWN"}, {"plan_state": "INVALID"},
    {"vetoes": ["TECHNICAL_HARD_RISK"]}, {"admission_state": "BLOCKED"},
])
def test_missing_or_failed_execution_or_admission_not_in_cohort(change):
    a = row()
    a["r28"].update(change)
    assert cohort(a) is None


def test_incomplete_or_swapped_report_population_refused_even_for_excluded_symbol():
    refs = [dict(symbol=s, report_sha256=digest(s), schema=SCHEMA) for s in ("TEST", "EXCLUDED")]
    bundle = {"reports": refs[:1], "stale_reports": refs[1:]}
    comp = dict(total=2, rows=deepcopy(refs), schema="les-r26-r28-fixed-report-review/v1",
                source_bundle_id=digest(bundle))
    assert list(bind_refs(comp, bundle)) == ["TEST", "EXCLUDED"]
    comp["rows"][1]["report_sha256"] = digest("OTHER")
    with pytest.raises(ValueError, match="REFERENCE_MISMATCH"):
        bind_refs(comp, bundle)
    comp["rows"].pop()
    with pytest.raises(ValueError, match="UNIVERSE_MISMATCH"):
        bind_refs(comp, bundle)


def test_native_valuation_fail_can_be_a_verified_warning_but_unknown_cannot():
    a = row()
    a["gate_states"]["VALUATION"] = "FAIL"
    assert cohort(a) == "VERIFIED_TACTICAL_ADMISSION"  # separately authorized tactical warning
    a["gate_states"]["VALUATION"] = "UNKNOWN"
    assert cohort(a) is None
