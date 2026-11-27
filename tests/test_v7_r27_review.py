"""R27 does not turn missing sources or negative earnings into a BUY."""
from copy import deepcopy
from unittest.mock import patch

import pytest

from domain.les_v7.contracts import GateReceipt, identity
from domain.les_v7.evidence_r27 import bound_premise_failure, veto_states
from domain.les_v7.native_evidence import _receipt
from domain.les_v7.policy_r26 import BASELINE_VERSION as R26
from domain.les_v7.policy_r27 import BASELINE_VERSION as R27
from domain.les_v7.report import validate_report
from domain.les_v7.rule_baseline import baseline_policy, current_source_baseline_version
from domain.les_v7.rule_score_r25 import score_factors_r25, score_policy as r25
from domain.les_v7.rule_score_r27 import score_factors_r27, score_policy as r27
from domain.les_v7.valuation_eps_receipt import TACTICAL_PRODUCER
from domain.les_v7.valuation_recovery_r15 import policy as valuation_policy
from domain.strategies.low_entry_v6_hybrid import ContextSelection
from domain.strategies.low_entry_v6_signals import hard_vetoes
from tests.strategies.test_v7_rule_baseline import unit_features
from tests.strategies.test_v7_rule_score_r4 import CONFIG, plan
from tests.test_v7_r19_pipeline import native
from tests.test_v7_r25_pipeline import bound_market

AT = "2026-11-18T11:00:00Z"


def test_veto_requires_only_decisive_evidence():
    f = dict(new_lows3=1, ema5_slope=.1, support_break=False, gap=0,
             market_regime="RISK_OFF", new_low=False)
    assert set(veto_states(f).values()) == {False}
    f.update(new_lows3=3, clv=-.4)
    assert veto_states(f)["PERSISTENT_NEW_LOW"] is None
    f["undercut_reclaim"] = False
    assert veto_states(f)["PERSISTENT_NEW_LOW"] is True
    f["score_availability"] = {"clv": False}
    assert veto_states(f)["PERSISTENT_NEW_LOW"] is None


@pytest.mark.parametrize("state", [True, False])
def test_complete_hybrid_predicates_match_legacy(state):
    f = dict(new_lows3=3 if state else 0, ema5_slope=-.2, ema20_slope=-.1,
             atr_expansion=1.4, r5=-.15, atr_percent=.05, close=90., open=95.,
             support=96., volume_ratio=1.6, gap=-.05, clv=-.7,
             support_break=state, undercut_reclaim=False, new_low=state,
             market_regime="RISK_OFF", market_ready=True, rs20=-.07,
             rs_slope5=-.04, resilience=-.5)
    assert tuple(k for k, v in veto_states(f).items() if v is True) == hard_vetoes(f)
    assert None not in veto_states(f).values()


@pytest.mark.parametrize("eps", [True, False])
def test_premise_failure_reproduces_proof_without_late_quote_annotation(eps):
    p = valuation_policy()
    binding = {"symbol": "TEST"}
    reasons = ["NON_POSITIVE_CURRENT_EPS" if eps else "NON_POSITIVE_REPORTED_PRIOR_OPERATING_INCOME"]
    result = dict(status="FAIL", reasons=reasons, return_basis="PRICE_RETURN_ONLY",
        policy=p, policy_id=identity(p))
    if eps:
        result["observed_inputs"] = dict(current_eps=0., prior_eps=1., eps_basis="DILUTED")
    receipt = _receipt("VALUATION", "FAIL", binding=binding, source={"test": "original"},
        available=AT, cutoff=AT, reasons=reasons, result=result, producer_version=TACTICAL_PRODUCER)
    receipt["valuation_diagnostics"] = dict(result, quote_pe_component={"state": "UNKNOWN"})
    gate = GateReceipt.bind(receipt, gate_id="VALUATION", inputs=binding, cutoff=AT)
    expected = ("VALUATION_VERIFIED_EPS_PREREQUISITE_FAIL" if eps
                else "VALUATION_VERIFIED_OPERATING_PREREQUISITE_FAIL")
    assert bound_premise_failure(receipt, gate=gate, cutoff=AT) == expected
    tampered = deepcopy(receipt)
    tampered["valuation_diagnostics"]["extra"] = 1
    assert bound_premise_failure(tampered, gate=gate, cutoff=AT) is None
    assert bound_premise_failure(receipt, gate=gate, cutoff="2026-11-18T10:59:00Z") is None
    assert bound_premise_failure(receipt, gate=None, cutoff=AT) is None


@pytest.mark.parametrize("changes,extra", [
    ({}, 10/3), ({"clv": 0.}, 0), ({"support_intact": False}, 0),
    ({"ema5_slope": None}, 0), ({"score_availability": {"ema5_slope": False}}, 0),
    ({"ema20_slope": None}, 0), ({"no_new_low2": None}, 0),
])
def test_recovery_uses_one_fixed_ema_slot_and_does_not_impute(changes, extra):
    f = dict(unit_features(), history_ready=True, market_ready=True, close=100.,
        low=98., support=95., support_intact=True, no_new_low2=True, clv=.4,
        ema5_slope=.20, ema20_slope=-.05)
    f.update(changes)
    args = f, ContextSelection("TREND_PULLBACK", ()), plan(), dict(spread=.003, adv=1e8)
    a, b = (fn(*args, config=CONFIG, policy=p())["score_evidence"] for fn, p in (
        (score_factors_r25, r25), (score_factors_r27, r27)))
    assert b["formal_score"] - a["formal_score"] == pytest.approx(extra)
    assert b["available_weight"] == a["available_weight"]
    assert sum(c["weight"] for c in b["conditions"]) == pytest.approx(100)


def test_registered_candidate_validates_native_report_without_changing_daily_default():
    with patch("tests.test_v7_r25_pipeline.AT", AT):
        value = bound_market()
    old, new = (native(value, v) for v in (R26, R27))
    validate_report(new)
    assert new["pae_authorization"]["account_sha256"] == old["pae_authorization"]["account_sha256"]
    assert not new["pae_authorization"]["live_order_authorized"]
    assert new["diagnostics"]["execution_assessment"]["state"] == old["diagnostics"]["execution_assessment"]["state"]
    fixed = baseline_policy(version=R26)
    assert identity(fixed) == "d9bea3e5a35d1c2ea238980e1e8eb3ad5fea3dd0597d04cdf0327a51b46f9c21"
    assert current_source_baseline_version(AT) == R26
    from examples.compare_les_r27 import compare
    result = compare(old)
    assert result["r26"]["decision"] == old["envelope"]["strategy"]["strategy_decision"]
    assert result["r27"]["decision"] == new["envelope"]["strategy"]["strategy_decision"]
    assert result["r27"]["score"]["final_score"] == new["envelope"]["score"]["final_score"]
    from infrastructure.report.low_entry_v7_renderer import render_reports
    for name, report in (("R26", old), ("R27", new)):
        html = render_reports([report])
        assert f'data-entry-policy="{name}"' in html
        assert "BUY 70／BUY_SMALL 55" in html
        assert "BUY 72／BUY_SMALL 62" not in html
