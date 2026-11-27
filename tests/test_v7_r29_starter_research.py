from copy import deepcopy

import pytest

from domain.les_v7.research_starter_r29 import assess, policy
from domain.les_v7.routing_r15 import _score


def case(raw=56., cap=.005):
    ledger = dict(conditions=[dict(id="synthetic", weight=100., observed=True, fraction=raw/100)])
    warnings = dict(RISK_OFF=5., R19_VALUATION_PRICE_WARNING=6., R19_BEAR_SCENARIO_WARNING=3.)
    return dict(score_evidence=ledger, technical_vetoes=[], entry_admission=dict(
        state="ALLOWED", tactical_small_allowed=True, tactical_total_cap=cap,
        tactical_grade=dict(state="ALLOWED_WITH_WARNING")), r19_route_evaluation=dict(
        selected_route="TACTICAL", plan_state="READY", source_state="VERIFIED", source_unknowns=[],
        nominal_penalties=dict(tactical=dict(warnings)), tactical=dict(penalties=warnings)))


def study(calc, decision="AVOID", errors=()):
    prior = _score(calc["score_evidence"], calc["r19_route_evaluation"]["tactical"]["penalties"])
    if errors:
        prior.update(final_score=None)
    return assess(calc, score=prior, decision=decision, input_errors=errors)


@pytest.mark.parametrize("raw,decision", [(54.99,"AVOID"), (55.,"BUY_SMALL"), (90.,"BUY_SMALL")])
def test_warning_is_moved_only_to_verified_starter_cap(raw, decision):
    c = case(raw)
    original = deepcopy(c)
    r = study(c)
    assert r["decision"] == decision and r["score"]["final_score"] == pytest.approx(raw)
    assert r["research_cap"] == .0025 and r["native_cap"] == .005 and c == original
    assert policy()["order_authority"] is False
    assert study(case(raw, cap=.01))["score"] == r["score"]


def test_new_or_unreviewed_deduction_is_still_charged():
    c = case()
    c["r19_route_evaluation"]["tactical"]["penalties"]["OTHER"] = 2.
    r = study(c)
    assert r["score"]["final_score"] == pytest.approx(54.) and r["decision"] == "AVOID"
    assert "OTHER" not in r["transferred_warnings"]


@pytest.mark.parametrize("path,k,v", [
    ("entry_admission","state","UNKNOWN"), ("entry_admission","state","BLOCKED"),
    ("entry_admission","tactical_small_allowed",False), ("entry_admission","tactical_grade",dict(state="UNKNOWN")),
    ("r19_route_evaluation","source_state","FAIL"), ("r19_route_evaluation","source_unknowns",["TRADING_STATUS"]),
    ("r19_route_evaluation","plan_state","INVALID"), ("r19_route_evaluation","plan_state","UNKNOWN"),
    ("r19_route_evaluation","selected_route","CORE"),
])
def test_gates_cannot_be_compensated(path,k,v):
    c = case(90)
    c[path][k] = v
    assert not study(c)["eligible_before_score"]


@pytest.mark.parametrize("decision", ["NO_BUY","DATA_INSUFFICIENT","BUY","WATCH_ONLY"])
def test_no_upgrade_or_core_downgrade(decision):
    r = study(case(90), decision)
    assert not r["eligible_before_score"] and r["decision"] == decision


def test_veto_stale_inputs_and_bad_cap():
    c = case()
    c["technical_vetoes"] = ["SUPPORT_BROKEN"]
    assert not study(c)["eligible_before_score"]
    assert study(case(), "DATA_INSUFFICIENT", ["STALE_PRICE"])["score"]["final_score"] is None
    with pytest.raises(ValueError, match="CAP"):
        study(case(cap=float("nan")))


def test_frozen_native_control_reproduced_and_tampering_fails():
    from examples.compare_les_r27 import compare as control
    from examples.research.compare_les_r29 import compare
    from domain.les_v7.policy_r26 import BASELINE_VERSION
    from tests.test_v7_r28_recovery import market, native
    report = native(market("neutral"), BASELINE_VERSION)
    saved = control(report, include_r28=True)
    result = compare(report, saved)
    assert result["r28"]["score"] == saved["r28"]["score"]
    assert result["r28"]["decision"] == saved["r28"]["decision"]
    saved["r28"]["ledger_sha256"] = "0"*64
    with pytest.raises(ValueError, match="CONTROL_DID_NOT_REPRODUCE"):
        compare(report, saved)
