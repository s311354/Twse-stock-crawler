"""Release routing/authorization from synthetic observations; never a realized trade."""
from copy import deepcopy
from dataclasses import replace
from datetime import timedelta
import json
from unittest.mock import patch

import pytest

from application.les_v7_preflight import daily_v7_preflight
from application.low_entry_v7_daily import daily_report
from application.market_history import MarketHistoryAssembler
from application.valuation_peers_r10 import capture_comparison_contexts
from domain.les_v7 import policy_r29 as release
from domain.les_v7.contracts import identity, timestamp
from domain.les_v7.report import validate_report
from domain.les_v7.rule_baseline import baseline_policy, daily_source_baseline_version, require_baseline_policy
from domain.les_v7.rule_score_r28 import BASELINE_VERSION as PRIOR
from tests.test_v7_default_baseline import configured
from tests.test_v7_r25_pipeline import bound_market


AFTER = "2026-11-20T01:49:10Z"


def market(kind):
    with patch("tests.test_v7_r25_pipeline.AT", AFTER):
        return replace(bound_market(kind), default_sector="ELEC")


def run(m):
    return daily_report(MarketHistoryAssembler().build(capture_comparison_contexts(m), 0))


@pytest.fixture
def release_active(monkeypatch):
    # Exercise the actual scoped selector before and after flipping the release clock.
    monkeypatch.setattr(release, "DAILY_ACTIVATED_AT", AFTER)


def test_scoped_forward_only_preflight(release_active, tmp_path):
    at = timestamp(AFTER)
    def version(t, profile="ELEC", market="TWSE"):
        return daily_source_baseline_version(t, market=market, profile=profile)
    assert version(at-timedelta(microseconds=1)) == PRIOR
    assert version(at) == release.BASELINE_VERSION
    assert version(at, "ELECCOMP") == version(at, "ELEC", "TPEX") == version(at,None) == PRIOR
    new = baseline_policy(version=release.BASELINE_VERSION)
    assert new["predecessor_policy_id"] == identity(baseline_policy(version=PRIOR))
    with pytest.raises(ValueError, match="NOT_AVAILABLE_AT_CUTOFF"):
        require_baseline_policy(new,market="TWSE",cutoff="2026-11-18T01:49:10Z")
    result = daily_v7_preflight(configured(tmp_path), checked_at=at, profile="ELEC")
    assert result["rule_baseline_policy_id"] == identity(new)
    assert result["formal_entry_enabled"] and not result["order_authority"]


def test_shipped_activation_boundary_and_retained_policy_ids():
    at = timestamp(release.DAILY_ACTIVATED_AT)
    assert at >= timestamp(release.AVAILABLE_AT)
    kwargs = dict(market="TWSE", profile="ELEC")
    assert daily_source_baseline_version(at-timedelta(microseconds=1), **kwargs) == PRIOR
    assert daily_source_baseline_version(at, **kwargs) == release.BASELINE_VERSION
    assert identity(baseline_policy(version=PRIOR)) == "2e378e4d2992454e30fc2c6c55d07dd3968ac7d1ae8458035e6de4e0713a6ef2"
    assert identity(baseline_policy(version=release.BASELINE_VERSION)) == "d7aecf6689dd3f0a826654f3a82bfb2f184b8761c8a3a08932952d605a6adb93"


@pytest.mark.parametrize("kind,signal", [("neutral","BUY_SMALL"), ("core","BUY")])
def test_daily_to_account_and_renderer(release_active,kind,signal):
    from infrastructure.report.low_entry_v7_renderer import render_reports
    report = run(market(kind))
    validate_report(report)
    d = report["diagnostics"]
    assert d["rule_baseline"]["policy"]["policy_version"] == release.BASELINE_VERSION
    assert report["envelope"]["strategy"]["strategy_decision"] == signal
    sizing = d["r19_route_evaluation"]["r29_starter"]
    auth = report["pae_authorization"]
    assert auth["authorized"] and auth["live_order_authorized"] is False
    assert 'data-entry-policy="R29"' in render_reports([report])
    if signal == "BUY_SMALL":
        from domain.les_v7.allocation import authorize_candidate
        assert sizing["eligible_before_score"]
        assert sizing["total_cap"] == d["entry_admission"]["small_total_cap"]
        assert auth["position_fraction"] <= auth["maximum_total_weight"] <= sizing["total_cap"]
        assert auth["small_risk_fraction"] == d["entry_admission"]["tactical_risk_fraction"]
        # A cap constrains TOTAL holdings, not a fresh allocation on every run.
        account = auth["account"]
        held = int(account["value"] * sizing["total_cap"] / d["reference_plan"]["signal_close"]) + 1
        capped = authorize_candidate(report, dict(account, positions=[dict(symbol=report["symbol"],shares=held)]))
        assert not capped["authorized"] and capped["indicative_shares"] == 0
        assert capped["incremental_weight_capacity"] == 0
        wrong = deepcopy(report)
        wrong["diagnostics"]["entry_admission"]["small_total_cap"] *= 2
        with pytest.raises(ValueError):
            validate_report(wrong)
    else:
        assert not sizing["eligible_before_score"] and "r29_starter_sizing" not in d["entry_admission"]


def test_unknown_and_stale_never_authorized(release_active):
    m = market("neutral")
    report = run(replace(m, trading_restrictions={}))
    assert report["envelope"]["strategy"]["strategy_decision"] not in {"BUY","BUY_SMALL"}
    assert "TRADING_STATUS" in report["diagnostics"]["r19_route_evaluation"]["source_unknowns"]
    assert not report["pae_authorization"]["authorized"]
    history = MarketHistoryAssembler().build(capture_comparison_contexts(m),0)
    history.attrs["les_v6_analysis_session"] = "2026-11-20"
    stale = daily_report(history)
    assert "STALE_MARKET_DATA" in stale["diagnostics"]["daily_input_errors"]
    assert stale["envelope"]["score"]["final_score"] is None and not stale["pae_authorization"]["authorized"]


def test_pae_keeps_verified_weight_and_checks_identity(release_active):
    from application.analysis_dataset import AnalysisDatasetBuilder
    from application.portfolio_allocation_v2 import PortfolioAllocationV2Pipeline
    from application.portfolio_contracts import PortfolioRuntimeContext
    from domain.les_v7.pae_starter_r26 import R29PortfolioSecurityV2
    decision = AnalysisDatasetBuilder().build_decisions(market("neutral"),[[1,1,1,1,.01]])[0]
    report = json.loads(decision.value("LES v7 Report"))
    auth = report["pae_authorization"]
    account = auth["account"]
    ctx = PortfolioRuntimeContext(account_equity=account["value"],current_cash=account["available_cash"],
                                 positions=(),default_sector="ELEC")
    adapter = PortfolioAllocationV2Pipeline()
    adapter._validate_v7_account(decision, account["value"], account["available_cash"], ())
    candidate = adapter._security(decision, ctx, position=None)
    assert type(candidate) is R29PortfolioSecurityV2
    assert candidate.les_position_cap <= auth["maximum_total_weight"]
    assert candidate.executable_shares == auth["indicative_shares"]
    with pytest.raises(ValueError,match="NATIVE_POLICY_BINDING_MISMATCH"):
        replace(candidate,native_baseline_policy_id=identity(baseline_policy(version=PRIOR)))
