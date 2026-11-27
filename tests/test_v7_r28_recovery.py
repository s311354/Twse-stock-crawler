"""Synthetic decision-boundary tests; never used to fill the ELEC observations."""
from copy import deepcopy
from dataclasses import replace
from datetime import timedelta
import json
from unittest.mock import patch

import pytest

from domain.les_v7 import rule_score_r28 as r28
from domain.les_v7.contracts import identity, timestamp
from domain.les_v7.pae_starter_r26 import R28PortfolioSecurityV2
from domain.les_v7.policy_r26 import BASELINE_VERSION as R26
from domain.les_v7.policy_r27 import BASELINE_VERSION as R27
from domain.les_v7.report import validate_report
from domain.les_v7.rule_baseline import baseline_policy, current_source_baseline_version, require_baseline_policy
from domain.les_v7.rule_score_r27 import score_factors_r27, score_policy as prior_policy
from domain.strategies.low_entry_v6_hybrid import ContextSelection
from tests.strategies.test_v7_rule_baseline import unit_features
from tests.strategies.test_v7_rule_score_r4 import CONFIG, plan
from tests.test_v7_r19_pipeline import native
from tests.test_v7_r25_pipeline import bound_market

AFTER = "2026-11-19T01:49:10Z"


@pytest.mark.parametrize("edits,earns", [
    ({}, True), ({"low": 89.}, False), ({"drawdown60": -.02}, False),
    ({"close": 94.}, False), ({"clv": None}, False), ({"clv": -.6}, False),
    ({"market_ready": False}, False), ({"undercut_reclaim": False}, False),
    ({"score_availability": {"previous_swing_low": False}}, False),
])
def test_structure_slot_uses_confirmed_reclaim_without_stacking(edits, earns):
    raw = dict(unit_features(), history_ready=True, market_ready=True,
        undercut_reclaim=True, higher_low=False, drawdown60=-.16, clv=.8,
        previous_swing_low=95., swing_low=90., low=92., close=97.,
        support_intact=True, no_new_low2=True, atr14=1., atr_expansion=1.)
    args = (dict(raw, **edits), ContextSelection("REVERSAL", ()), plan(), dict(spread=.003, adv=1e8))
    a, b = (fn(*args, config=CONFIG, policy=p())["score_evidence"] for fn,p in
        ((score_factors_r27, prior_policy), (r28.score_factors_r28, r28.score_policy)))
    before, after = [{c["id"]: c for c in e["conditions"]} for e in (a, b)]
    assert {key for key in before if before[key] != after[key]} == ({"structure:low_structure"} if earns else set())
    assert b["available_weight"] == a["available_weight"]
    assert b["formal_score"] == pytest.approx(sum(x["earned_points"] for x in after.values()))
    if earns:
        assert after["structure:low_structure"]["fraction"] == .4
        assert b["formal_score"] - a["formal_score"] == pytest.approx(.4 * after["structure:low_structure"]["weight"])


@pytest.mark.parametrize("raw", [None, 0., 1., 14., 54.99, 55., 70., 100.])
def test_warning_scale_keeps_missing_zero_and_entry_threshold(raw):
    nominal = dict(RISK_OFF=3., PRICE=10.)
    applied = r28.applied_penalties(nominal, raw=raw, small_minimum=55.)
    assert nominal == dict(RISK_OFF=3., PRICE=10.)
    if raw is None or raw >= 55:
        assert applied == nominal
    else:
        final = raw - sum(applied.values())
        assert 0 <= final <= raw < 55 and (final == 0) == (raw == 0)
        assert final == pytest.approx(raw * (1 - 13 / 55))


def test_candidate_and_activation_are_separate(monkeypatch):
    cut = timestamp(AFTER)
    monkeypatch.setattr(r28, "DAILY_ACTIVATED_AT", AFTER)
    assert current_source_baseline_version(cut - timedelta(microseconds=1)) == R26
    assert current_source_baseline_version(cut) == r28.BASELINE_VERSION
    assert current_source_baseline_version("2026-11-18T01:49:10Z") == R26
    old, new = [baseline_policy(version=v) for v in (R27, r28.BASELINE_VERSION)]
    assert new["predecessor_policy_id"] == identity(old)
    for key in ("model_spec", "reference_policy", "unified_technical_policy", "entry_admission_policy",
                "native_risk_limits", "native_open_slot_policy", "valuation_policy", "quality_policy"):
        assert new[key] == old[key]
    with pytest.raises(ValueError, match="NOT_AVAILABLE_AT_CUTOFF"):
        require_baseline_policy(new, market="TWSE", cutoff=timestamp(r28.AVAILABLE_AT)-timedelta(seconds=1))


def test_shipped_daily_preflight_is_forward_only_and_retains_version_id(tmp_path):
    from application.les_v7_preflight import daily_v7_preflight
    from domain.les_v7.rule_baseline import CURRENT_SOURCE_BASELINE_POLICY
    from tests.test_v7_default_baseline import configured
    at = timestamp(r28.DAILY_ACTIVATED_AT)
    assert at > timestamp(r28.AVAILABLE_AT)
    assert current_source_baseline_version(at - timedelta(microseconds=1)) == R26
    assert current_source_baseline_version(at) == CURRENT_SOURCE_BASELINE_POLICY == r28.BASELINE_VERSION
    result = daily_v7_preflight(configured(tmp_path), checked_at=at)
    assert result["state"] == "READY" and result["formal_entry_enabled"] and not result["order_authority"]
    assert result["prediction_status"] == result["calibration_status"] == "NOT_APPLICABLE"
    assert result["rule_baseline_policy"]["policy_version"] == r28.BASELINE_VERSION
    assert result["rule_baseline_policy_id"] == "2e378e4d2992454e30fc2c6c55d07dd3968ac7d1ae8458035e6de4e0713a6ef2"


def market(kind):
    with patch("tests.test_v7_r25_pipeline.AT", AFTER):
        return bound_market(kind)


@pytest.mark.parametrize("restriction_bound", [True, False])
def test_ordinary_daily_source_selects_r28_and_requires_trading_status(restriction_bound):
    from application.low_entry_v7_daily import daily_report
    from application.market_history import MarketHistoryAssembler
    from application.valuation_peers_r10 import capture_comparison_contexts
    value = market("neutral")
    if not restriction_bound:
        value = replace(value, trading_restrictions={})
    report = daily_report(MarketHistoryAssembler().build(capture_comparison_contexts(value), 0))
    validate_report(report)
    d = report["diagnostics"]
    assert d["rule_baseline"]["policy"]["policy_version"] == r28.BASELINE_VERSION
    trade = next(g for g in d["gate_receipts"] if g["gate_id"] == "TRADING_STATUS")
    decision = report["envelope"]["strategy"]["strategy_decision"]
    assert trade["state"] == ("PASS" if restriction_bound else "UNKNOWN")
    if restriction_bound:
        assert decision == "BUY_SMALL"
    else:
        assert decision not in {"BUY", "BUY_SMALL"} and not report["pae_authorization"]["authorized"]


@pytest.mark.parametrize("kind", ["core", "neutral", "pullback"])
def test_native_r28_recalculates_both_routes_and_renders_actual_penalty(kind):
    from infrastructure.report.low_entry_v7_renderer import render_reports
    value = market(kind)
    a, b = (native(value, v) for v in (R27, r28.BASELINE_VERSION))
    validate_report(a)
    validate_report(b)
    ad, bd = a["diagnostics"], b["diagnostics"]
    # Plan evidence includes policy identity. Both versions must reproduce
    # their own IDs; all plan economics and execution checks must match.
    pa, pb = (d["reference_plan"] for d in (ad, bd))
    assert dict(pa, evidence_id=pb["evidence_id"]) == pb
    ra, rb = (d["execution_assessment"] for d in (ad, bd))
    for plan_data, assessment in ((pa, ra), (pb, rb)):
        assert identity(plan_data) == assessment["operands"]["plan_id"]
        assert identity({k: v for k, v in assessment.items() if k != "assessment_id"}) == assessment["assessment_id"]
    assert dict(ra, operands=dict(ra["operands"], plan_id=identity(pb)), assessment_id=rb["assessment_id"]) == rb
    assert ad["quality"] == bd["quality"]
    assert a["pae_authorization"]["account_sha256"] == b["pae_authorization"]["account_sha256"]
    assert not b["pae_authorization"]["live_order_authorized"]
    scored = b["envelope"]["score"]
    routes = bd["r19_route_evaluation"]
    selected = routes[routes["selected_route"].lower()]["score"]
    assert {key: scored[key] for key in selected} == selected
    assert b["envelope"]["strategy"]["strategy_decision"] == ("BUY" if kind == "core" else "BUY_SMALL")
    assert scored["total_penalty"] == pytest.approx(sum(bd["penalties"].values()))
    html = render_reports([b])
    assert 'data-entry-policy="R28"' in html and '名目扣分' in html and 'BUY 70／BUY_SMALL 55' in html
    damaged = deepcopy(b)
    damaged["diagnostics"]["r19_route_evaluation"]["nominal_penalties"]["core"]["FAKE"] = 1.
    with pytest.raises(ValueError):
        validate_report(damaged)


def test_r28_pae_cannot_use_old_policy_hash():
    from application.analysis_dataset import AnalysisDatasetBuilder
    from application.portfolio_allocation_v2 import PortfolioAllocationV2Pipeline
    from application.portfolio_contracts import PortfolioRuntimeContext
    with patch("domain.les_v7.rule_baseline.current_source_baseline_version", return_value=r28.BASELINE_VERSION):
        d = AnalysisDatasetBuilder().build_decisions(market("neutral"), [[1,1,1,1,.01]])[0]
    report = json.loads(d.value("LES v7 Report"))
    quota = report["pae_authorization"]
    account = quota["account"]
    ctx = PortfolioRuntimeContext(account_equity=account["value"], current_cash=account["available_cash"],
        positions=(), default_sector="ELEC")
    pipeline = PortfolioAllocationV2Pipeline()
    pipeline._validate_v7_account(d, account["value"], account["available_cash"], ())
    security = pipeline._security(d, ctx, position=None)
    assert type(security) is R28PortfolioSecurityV2
    assert security.native_baseline_policy_id == identity(baseline_policy(version=r28.BASELINE_VERSION))
    assert security.executable_shares == quota["indicative_shares"]
    with pytest.raises(ValueError, match="NATIVE_POLICY_BINDING_MISMATCH"):
        replace(security, native_baseline_policy_id=identity(baseline_policy(version=R26)))
