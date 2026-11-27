"""Release checks: a narrowly scoped starter threshold, never a daily quota."""
from copy import deepcopy
from datetime import timedelta

import pytest

from application.les_v7_preflight import daily_v7_preflight
from domain.les_v7 import policy_r29, policy_r30
from domain.les_v7.contracts import identity, timestamp
from domain.les_v7.routing_r15 import _score
from domain.les_v7.rule_baseline import baseline_policy, daily_source_baseline_version, require_baseline_policy
from tests.test_v7_default_baseline import configured
from tests.test_v7_r29_starter_research import case


def calculated(points, decision="AVOID"):
    calc = case(points)
    calc["entry_admission"]["assessment_id"] = identity(calc["entry_admission"])
    penalties = dict(calc["r19_route_evaluation"]["tactical"]["penalties"])
    calc.update(score=_score(calc["score_evidence"], penalties), penalties=penalties, decision=decision)
    return calc


@pytest.mark.parametrize("points,expected", [(44.999,"AVOID"),(45.,"BUY_SMALL"),(50.,"BUY_SMALL"),(55.,"BUY_SMALL")])
def test_only_verified_starter_floor_changes(points, expected):
    old = policy_r29.apply_starter(calculated(points))
    new = policy_r30.apply_starter(calculated(points))
    assert old["score"] == new["score"] and new["decision"] == expected
    assert old["decision"] == ("BUY_SMALL" if points >= 55 else "AVOID")
    old_size, new_size = (v["entry_admission"] for v in (old, new))
    assert new_size["small_total_cap"] == old_size["small_total_cap"] == .0025
    assert new_size["assessment_id"] != old_size["assessment_id"]
    assert new_size["r30_starter_sizing"]["policy_id"] == identity(policy_r30.starter_policy())


@pytest.mark.parametrize("where,key,bad", [
    ("entry_admission","state","UNKNOWN"), ("entry_admission","state","BLOCKED"),
    ("entry_admission","tactical_small_allowed",False),
    ("r19_route_evaluation","source_unknowns",["TRADING_STATUS"]),
    ("r19_route_evaluation","source_state","FAIL"),
    ("r19_route_evaluation","plan_state","INVALID"), ("r19_route_evaluation","selected_route","CORE"),
])
def test_size_exception_never_waives_verification(where,key,bad):
    calc = calculated(50)
    calc[where][key] = bad
    old = deepcopy(calc["entry_admission"])
    result = policy_r30.apply_starter(calc)
    assert result["decision"] == "AVOID" and result["entry_admission"] == old
    assert not result["r19_route_evaluation"]["r30_starter"]["eligible_before_score"]


def test_policy_cutoff_scope_and_hash(tmp_path):
    release = timestamp(policy_r30.DAILY_ACTIVATED_AT)
    assert release >= timestamp(policy_r30.AVAILABLE_AT)
    options = dict(market="TWSE", profile="ELEC")
    old = baseline_policy(version=policy_r29.BASELINE_VERSION)
    new = baseline_policy(version=policy_r30.BASELINE_VERSION)
    assert new["predecessor_policy_id"] == identity(old) == "d7aecf6689dd3f0a826654f3a82bfb2f184b8761c8a3a08932952d605a6adb93"
    assert old["unified_technical_policy"] == new["unified_technical_policy"]
    assert new["unified_technical_policy"]["buy_minimum"] == 70
    assert new["score_adjustment_policy"]["verified_tactical_policy"]["starter_minimum"] == 45
    assert daily_source_baseline_version(release-timedelta(microseconds=1), **options) == policy_r29.BASELINE_VERSION
    assert daily_source_baseline_version(release, **options) == policy_r30.BASELINE_VERSION
    assert daily_source_baseline_version(release, market="TWSE", profile="SEMI") != policy_r30.BASELINE_VERSION
    assert daily_source_baseline_version(release, market="TPEX", profile="ELEC") != policy_r30.BASELINE_VERSION
    assert daily_v7_preflight(configured(tmp_path), checked_at=release, profile="ELEC")["rule_baseline_policy_id"] == identity(new)
    with pytest.raises(ValueError, match="NOT_AVAILABLE_AT_CUTOFF"):
        require_baseline_policy(new,market="TWSE",cutoff="2026-11-20T00:57:02Z")
    new["score_adjustment_policy"]["verified_tactical_policy"]["starter_minimum"] = 0
    with pytest.raises(ValueError):
        require_baseline_policy(new,market="TWSE",cutoff=release.isoformat())


def test_release_verifier_binds_control_and_does_not_promote_missing_restriction():
    from dataclasses import replace
    from application.replay_contracts import digest
    from examples.research.compare_les_r30 import compare
    from examples.research.verify_r30_release import verify
    from tests.test_v7_r29_deployment import market, run

    report = run(replace(market("neutral"), trading_restrictions={}))
    ref = {k:report[k] for k in ("symbol", "signal_date", "parameter_version")}
    ref["report_sha256"] = digest(report)
    paired = compare(report,ref)
    result = verify(report,ref,paired)
    assert result["r30"] not in {"BUY","BUY_SMALL"} and not result["verified_starter"]
    with pytest.raises(ValueError, match="PAIRED_CONTROL_MISMATCH"):
        verify(report,ref,dict(paired, execution_id="0"*64))
