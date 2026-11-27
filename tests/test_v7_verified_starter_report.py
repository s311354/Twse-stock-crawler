"""Synthetic close: exercise the public daily finalizer, not just the scorer."""
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import pytest

from application.low_entry_v7_daily import project_report
from domain.les_v7 import policy_r30, policy_r31
from domain.les_v7.report import validate_report
from tests.test_v7_r25_pipeline import bound_market
from tests.test_v7_r29_deployment import run


def soft_close(release):
    with patch("tests.test_v7_r25_pipeline.AT", release.DAILY_ACTIVATED_AT):
        m = bound_market()
    # Flat index, lower close and volume. Inputs use the daily price x1000 scale.
    close = m.closes[0][-1] * .997
    volume = m.volumes[0][-1] * .5

    def last(history, value):
        return [history[0][:-1] + [value]]

    return replace(m, default_sector="ELEC", taiex_closes=[[1000.] * len(m.dates[0])],
                   closes=last(m.closes, close), volumes=last(m.volumes, volume),
                   bids=last(m.bids, close - 100.), asks=last(m.asks, close),
                   trade_values=last(m.trade_values, volume * close / 1000.))


@pytest.mark.parametrize("release,minimum", [(policy_r30, 45.), (policy_r31, 30.)])
def test_publication_accepts_native_verified_starter_below_generic_floor(release, minimum):
    report = run(soft_close(release))
    row = project_report(report, include_report=False)
    policy = report["diagnostics"]["rule_baseline"]["policy"]
    assert policy["policy_version"] == release.BASELINE_VERSION
    assert row["LES v7 Decision"] == "BUY_SMALL"
    assert row["LES v7 Required Score"] == minimum
    assert minimum <= row["LES v7 Final Score"] < policy["unified_technical_policy"]["small_minimum"]
    assert report["pae_authorization"]["authorized"] and not report["pae_authorization"]["live_order_authorized"]

    changed = deepcopy(report)
    changed["envelope"]["strategy"]["strategy_decision"] = "BUY"
    with pytest.raises(ValueError):
        validate_report(changed)


@pytest.mark.parametrize("release,decision,minimum", [
    (policy_r30, "AVOID", 45.), (policy_r31, "BUY_SMALL", 30.),
])
def test_score_between_versioned_floors(release, decision, minimum):
    # No industry benchmark: that optional contribution is not awarded. Do not
    # fabricate a score or patch any gates to force this boundary case.
    report = run(replace(soft_close(release), industry_benchmarks={}))
    row = project_report(report, include_report=False)
    assert 30. <= row["LES v7 Final Score"] < 45.
    assert row["LES v7 Required Score"] == minimum
    assert row["LES v7 Decision"] == decision
    assert report["pae_authorization"]["authorized"] is (decision == "BUY_SMALL")


def test_missing_source_cannot_use_or_forge_the_lower_floor():
    m = soft_close(policy_r31)
    report = run(replace(m, trading_restrictions={}))
    row = project_report(report, include_report=False)
    assert row["LES v7 Required Score"] == 55
    assert row["LES v7 Decision"] not in {"BUY", "BUY_SMALL"}
    assert not report["pae_authorization"]["authorized"]
    receipt = report["diagnostics"]["r19_route_evaluation"]["r31_starter"]
    assert receipt["eligible_before_score"] is False
    receipt["eligible_before_score"] = True
    with pytest.raises(ValueError, match="V7_TACTICAL_ROUTE_RECOMPUTATION_MISMATCH"):
        validate_report(report)
