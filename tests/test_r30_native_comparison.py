"""Synthetic contracts; not evidence of performance or a completed fill."""
from copy import deepcopy
from dataclasses import replace
from datetime import timedelta
import json

import pytest

from application.low_entry_v7_daily import _NATIVE_LIQUIDITY_FROM, _project_liquidity, project_report
from application.replay_contracts import digest
from domain.les_v7 import policy_r29
from examples.research.compare_les_r30 import build, compare
from examples.research.audit_r27_profitability import reconciled_margin
from examples.research.review_les_r30 import threshold_scenarios
from tests.test_v7_r29_deployment import market, run


def test_reproduce_native_control_and_keep_gap():
    report = run(replace(market("neutral"), trading_restrictions={}))
    ref = {k:report[k] for k in ("symbol", "signal_date", "parameter_version")}
    ref["report_sha256"] = digest(report)
    row = compare(report, ref)
    assert row["account_sha256"] == report["pae_authorization"]["account_sha256"]
    assert "TRADING_STATUS" in row["source_unknowns"]
    for key in ("r29","r30"):
        assert row[key]["decision"] not in {"BUY","BUY_SMALL"} and not row[key]["eligible_before_score"]
    with pytest.raises(ValueError, match="CONTROL_BINDING_MISMATCH"):
        compare(report, dict(ref, symbol="unrelated"))


def test_no_partial_or_swapped_universe(tmp_path):
    file = tmp_path/"index.json"
    body = dict(storage_schema="daily-reports/v2", reports=[dict(symbol="SYNTH")]*2)
    file.write_text(json.dumps(body))
    with pytest.raises(ValueError, match="MANIFEST_MISMATCH"):
        build(file, 1, 2, "incorrect")
    with pytest.raises(ValueError, match="INCOMPLETE_OR_DUPLICATE"):
        build(file, 1, 2, digest(body))


@pytest.mark.parametrize("state", ["PASS", "FAIL", "UNKNOWN"])
def test_liquidity_is_not_account_permission_and_old_cutoffs_are_unchanged(state):
    d = dict(rule_baseline=dict(policy=dict(policy_version=policy_r29.BASELINE_VERSION)),
             features=dict(spread=.001), execution_assessment=dict(liquidity=dict(state=state)))
    assert _project_liquidity(d, _NATIVE_LIQUIDITY_FROM, False) == state
    assert _project_liquidity(d, _NATIVE_LIQUIDITY_FROM, True) == state
    assert _project_liquidity(d, _NATIVE_LIQUIDITY_FROM-timedelta(microseconds=1), False) == "NOT_AUTHORIZED"


def test_valid_liquidity_and_unknown_restriction_does_not_get_shares(monkeypatch):
    import application.low_entry_v7_daily as daily
    report = run(replace(market("neutral"), trading_restrictions={}))
    monkeypatch.setattr(daily, "_NATIVE_LIQUIDITY_FROM", daily.timestamp(report["envelope"]["event"]["cutoff_at"]))
    projection = project_report(report, include_report=False)
    assert projection["Liquidity Status"] == "PASS"
    assert projection["LES v7 Execution Eligible"] is False and projection["建議股數"] == 0
    modified = deepcopy(report)
    modified["diagnostics"]["execution_assessment"]["liquidity"]["state"] = "FAIL"
    with pytest.raises(ValueError):
        project_report(modified, include_report=False)


def test_source_only_margin_is_not_a_quality_score_or_permission_to_replace_conflict():
    ops = dict(revenue=dict(verified_value=100.), cost_of_revenue=dict(verified_value=120.))
    def check(native):
        return reconciled_margin("gross_margin", ops, native, independent_fields=True)
    assert check(None)["verified_value"] == -.2 and not check(None)["native_scored_metric_present"]
    assert check(.2)["verified_value"] is None and check(.2)["native_scored_metric_present"]
    ops["cost_of_revenue"]["verified_value"] = None
    assert check(None)["verified_value"] is None


def test_only_score_changes_in_optional_research_threshold_grid():
    row = dict(symbol="SYNTH", source_state="VERIFIED", errors=[], source_unknowns=[], vetoes=[], plan_state="READY",
        admission="ALLOWED", liquidity="PASS", r30=dict(decision="AVOID",eligible_before_score=True,
        cap=.00125, score=dict(final_score=45.)))
    blocked = dict(row, symbol="BLOCKED", source_unknowns=["TRADING_STATUS"])
    stale = dict(row, symbol="STALE", errors=["STALE_MARKET_DATA"])
    assert [s["small"] for s in threshold_scenarios([row, blocked, stale])] == [[], [], ["SYNTH"]]
