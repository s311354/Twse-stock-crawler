from dataclasses import replace
from datetime import timedelta
import json
from unittest.mock import patch

import pytest

from application.low_entry_v7_daily import project_report
from domain.les_v7 import policy_r30, policy_r31
from domain.les_v7.contracts import identity, timestamp
from domain.les_v7.rule_baseline import baseline_policy, daily_source_baseline_version
from infrastructure.report.low_entry_v7_renderer import render_reports
from tests.test_v7_r25_pipeline import bound_market
from tests.test_v7_r29_deployment import run


@pytest.mark.parametrize("stop,atr,original,expected", [
    (92.,1.5,0.,1.), (88.,1.5,0.,.5), (84.,1.5,0.,0.),
    (92.,2.,0.,.5), (92.,2.5,0.,0.), (84.,2.5,.75,.75),
])
def test_only_bound_four_point_slot_changes(stop, atr, original, expected):
    from domain.les_v7.contracts import FACTORS
    from tests.test_r31_selloff_study import case
    receipt = dict(case(distance=atr), assessment_id="verified")
    slot = dict(id="execution:stop", group="execution", observed=True, weight=4.,
                fraction=original, earned_points=4.*original, sources=[])
    components = {k:dict(earned_points=0.,total_weight=10.) for k in FACTORS}
    components["execution"]["earned_points"] = slot["earned_points"]
    calc = dict(r19_route_evaluation=dict(execution_assessment_id="verified"),
                score_evidence=dict(conditions=[slot],components=components,formal_score=slot["earned_points"]),
                factor_ledger={"execution":{"earned":slot["earned_points"]}})
    policy_r31._refine(calc, stop, receipt, policy_r31.starter_policy()["stop_taper"])
    assert slot["fraction"] == pytest.approx(expected)
    assert calc["score_evidence"]["formal_score"] == pytest.approx(4*expected)
    assert calc["factor_ledger"]["execution"]["earned"] == pytest.approx(4*expected)
    receipt["assessment_id"] = "other"
    with pytest.raises(ValueError,match="UNVERIFIED_STOP"):
        policy_r31._refine(calc, stop, receipt, policy_r31.starter_policy()["stop_taper"])


def market(kind, monkeypatch):
    at = policy_r31.AVAILABLE_AT
    monkeypatch.setattr(policy_r31, "DAILY_ACTIVATED_AT", at)
    with patch("tests.test_v7_r25_pipeline.AT", at):
        return replace(bound_market(kind), default_sector="ELEC")


def test_forward_only_daily_scope(monkeypatch):
    at = timestamp(policy_r31.AVAILABLE_AT)
    monkeypatch.setattr(policy_r31, "DAILY_ACTIVATED_AT", at.isoformat())
    opts = dict(market="TWSE", profile="ELEC")
    assert daily_source_baseline_version(at-timedelta(microseconds=1), **opts) == policy_r30.BASELINE_VERSION
    assert daily_source_baseline_version(at, **opts) == policy_r31.BASELINE_VERSION
    assert daily_source_baseline_version(at, market="TPEX",profile="ELEC") != policy_r31.BASELINE_VERSION
    assert daily_source_baseline_version(at, market="TWSE",profile="SEMI") != policy_r31.BASELINE_VERSION
    old, new = (baseline_policy(version=p.BASELINE_VERSION) for p in (policy_r30,policy_r31))
    assert new["predecessor_policy_id"] == identity(old)
    for k in ("unified_technical_policy","reference_policy","model_spec","score_policy"):
        assert old[k] == new[k]


@pytest.mark.parametrize("kind,missing,required", [("core", False, 70), ("neutral",False,30), ("neutral",True,55)])
def test_daily_through_projection(kind, missing, required, monkeypatch):
    m = market(kind, monkeypatch)
    report = run(replace(m,trading_restrictions={}) if missing else m)
    d = report["diagnostics"]
    row = project_report(report, include_report=False)
    assert d["rule_baseline"]["policy"]["policy_version"] == policy_r31.BASELINE_VERSION
    assert row["LES v7 Required Score"] == required
    assert not report["pae_authorization"]["live_order_authorized"]
    assert bool(d["r19_route_evaluation"]["r31_starter"]["eligible_before_score"]) == (required == 30)
    if missing:
        assert row["LES v7 Decision"] not in {"BUY","BUY_SMALL"} and not row["LES v7 Execution Eligible"]
    else:
        assert row["LES v7 Decision"] == ("BUY" if required == 70 else "BUY_SMALL")
        if required == 30:
            auth = report["pae_authorization"]
            assert auth["policy_version"].endswith("_R31") and 0 < auth["position_fraction"] <= auth["maximum_total_weight"]
    html = render_reports([report])
    assert 'data-entry-policy="R31"' in html and "BUY_SMALL 30（僅已核實小倉）" in html


def test_pae_binds_new_policy(monkeypatch):
    from application.analysis_dataset import AnalysisDatasetBuilder
    from application.portfolio_allocation_v2 import PortfolioAllocationV2Pipeline
    from application.portfolio_contracts import PortfolioRuntimeContext
    from domain.les_v7.pae_starter_r26 import R31PortfolioSecurityV2
    decision = AnalysisDatasetBuilder().build_decisions(market("neutral", monkeypatch), [[1,1,1,1,.01]])[0]
    auth = json.loads(decision.value("LES v7 Report"))["pae_authorization"]
    a = auth["account"]
    ctx = PortfolioRuntimeContext(account_equity=a["value"], current_cash=a["available_cash"], positions=(), default_sector="ELEC")
    candidate = PortfolioAllocationV2Pipeline()._security(decision, ctx, position=None)
    assert type(candidate) is R31PortfolioSecurityV2 and candidate.executable_shares == auth["indicative_shares"] > 0
    assert candidate.les_position_cap <= auth["maximum_total_weight"]
