"""Synthetic native reports: selection, account capacity and actual fills are distinct."""
from copy import deepcopy
from dataclasses import replace
import json
from unittest.mock import patch

import pytest

from application.low_entry_v7_daily import project_report
from domain.les_v7 import policy_r30
from domain.les_v7.allocation import authorize_candidate
from infrastructure.report.low_entry_v7_renderer import render_reports
from tests.test_v7_r25_pipeline import bound_market
from tests.test_v7_r29_deployment import run


@pytest.fixture
def market_at_release(monkeypatch):
    # Deterministic release-day data; don't depend on the real activation clock.
    at = policy_r30.AVAILABLE_AT
    monkeypatch.setattr(policy_r30, "DAILY_ACTIVATED_AT", at)

    def market(kind):
        with patch("tests.test_v7_r25_pipeline.AT", at):
            return replace(bound_market(kind), default_sector="ELEC")
    return market


@pytest.mark.parametrize("kind,missing,required", [("neutral", False, 45), ("core", False, 70),
                                                   ("neutral", True, 55)])
def test_native_route_sets_required_score_without_fabricating_authorization(market_at_release, kind, missing, required):
    m = market_at_release(kind)
    report = run(replace(m, trading_restrictions={}) if missing else m)
    d = report["diagnostics"]
    assert d["rule_baseline"]["policy"]["policy_version"] == policy_r30.BASELINE_VERSION
    row = project_report(report, include_report=False)
    assert row["LES v7 Required Score"] == required
    assert row["Liquidity Status"] == d["execution_assessment"]["liquidity"]["state"]
    auth = report["pae_authorization"]
    assert not auth["live_order_authorized"]
    assert row["LES v7 Execution Eligible"] is auth["authorized"] is (not missing)
    if missing:
        assert row["LES v7 Decision"] not in {"BUY", "BUY_SMALL"}
    elif required == 70:
        assert row["LES v7 Decision"] == "BUY"
    else:
        assert row["LES v7 Decision"] == "BUY_SMALL"
        assert d["r19_route_evaluation"]["r30_starter"]["eligible_before_score"] is True
        assert auth["policy_version"] == "LES_V7_PAE_VERIFIED_STARTER_AUTHORIZATION_R30"
        assert 0 < auth["position_fraction"] <= auth["maximum_total_weight"] <= d["entry_admission"]["small_total_cap"]
        held = 1 + int(auth["account"]["value"] * auth["maximum_total_weight"] / d["reference_plan"]["signal_close"])
        capped = authorize_candidate(report, dict(auth["account"], positions=[dict(symbol=report["symbol"], shares=held)]))
        assert not capped["authorized"] and capped["indicative_shares"] == 0
        changed = deepcopy(report)
        changed["diagnostics"]["r19_route_evaluation"]["r30_starter"]["eligible_before_score"] = False
        with pytest.raises(ValueError):
            project_report(changed, include_report=False)
    html = render_reports([report])
    assert 'data-entry-policy="R30"' in html
    assert 'BUY 70／BUY_SMALL 45（僅已核實小倉）；其餘小倉門檻 55' in html
    assert 'BUY ≥70／BUY_SMALL ≥45（僅已核實小倉）；其餘小倉門檻 ≥55' in html


def test_pae_binds_r30_not_r29_and_does_not_expand_shares(market_at_release):
    from application.analysis_dataset import AnalysisDatasetBuilder
    from application.portfolio_allocation_v2 import PortfolioAllocationV2Pipeline
    from application.portfolio_contracts import PortfolioRuntimeContext
    from domain.les_v7.contracts import identity
    from domain.les_v7.pae_starter_r26 import R30PortfolioSecurityV2
    from domain.les_v7.policy_r29 import BASELINE_VERSION as R29
    from domain.les_v7.rule_baseline import baseline_policy
    decision = AnalysisDatasetBuilder().build_decisions(market_at_release("neutral"), [[1, 1, 1, 1, .01]])[0]
    auth = json.loads(decision.value("LES v7 Report"))["pae_authorization"]
    account = auth["account"]
    ctx = PortfolioRuntimeContext(account_equity=account["value"], current_cash=account["available_cash"],
                                  positions=(), default_sector="ELEC")
    adapter = PortfolioAllocationV2Pipeline()
    adapter._validate_v7_account(decision, account["value"], account["available_cash"], ())
    candidate = adapter._security(decision, ctx, position=None)
    assert type(candidate) is R30PortfolioSecurityV2
    assert candidate.les_position_cap <= auth["maximum_total_weight"]
    assert candidate.executable_shares == auth["indicative_shares"] > 0
    with pytest.raises(ValueError, match="NATIVE_POLICY_BINDING_MISMATCH"):
        replace(candidate, native_baseline_policy_id=identity(baseline_policy(version=R29)))


def test_stale_input_does_not_display_discounted_threshold_or_authorize(market_at_release):
    from application.low_entry_v7_daily import daily_report
    from application.market_history import MarketHistoryAssembler
    from application.valuation_peers_r10 import capture_comparison_contexts
    history = MarketHistoryAssembler().build(capture_comparison_contexts(market_at_release("neutral")), 0)
    history.attrs["les_v6_analysis_session"] = "2026-11-20"
    report = daily_report(history)
    assert "STALE_MARKET_DATA" in report["diagnostics"]["daily_input_errors"]
    row = project_report(report, include_report=False)
    assert row["LES v7 Required Score"] == 55
    assert row["LES v7 Execution Eligible"] is False and row["LES v7 Final Score"] is None
