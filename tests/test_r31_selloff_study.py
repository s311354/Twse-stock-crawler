"""Synthetic research-contract tests, not historical trades."""
from dataclasses import replace

import pytest

from examples.research.compare_r30_selloff import policy, study, tapered_stop
from tests.test_v7_r30_projection_pae import market_at_release
from tests.test_v7_r29_deployment import run


def case(entry=100., distance=1.5):
    return {"state":"PASS","liquidity":{"state":"PASS"},"tactical":{"state":"PASS",
        "close":{"state":"PASS"},"band":{"state":"PASS","entry":entry,
        "stop_atr":distance,"executable_band":[99.,entry]}}}


@pytest.mark.parametrize("stop,atr,credit", [
    (92,1.5,1.), (88,1.5,.5), (84,1.5,0.), (92,2.,.5), (92,2.5,0.),
])
def test_taper_on_worst_legal_entry_is_bounded(stop,atr,credit):
    assert tapered_stop(case(distance=atr),{"stop":stop},policy()) == pytest.approx(credit)


@pytest.mark.parametrize("stop",[None,False,0.,101.,float("nan")])
def test_invalid_stop_cannot_earn_credit(stop):
    assert tapered_stop(case(),{"stop":stop},policy()) is None


@pytest.mark.parametrize("mode",["unknown","blocked","liquidity","wrong_tick"])
def test_execution_cannot_be_bypassed(mode):
    receipt=case()
    if mode=="unknown":
        receipt["tactical"]["band"]["state"]="UNKNOWN"
    if mode=="blocked":
        receipt["tactical"]["close"]["state"]="FAIL"
    if mode=="liquidity":
        receipt["liquidity"]["state"]="UNKNOWN"
    if mode=="wrong_tick":
        receipt["tactical"]["band"]["executable_band"][1]=101.
    assert tapered_stop(receipt,{"stop":92.},policy()) is None


@pytest.mark.parametrize("kind",["core","neutral","missing_restriction"])
def test_bound_native_study_never_changes_core_or_compensates_for_unknown(kind,market_at_release):
    m=market_at_release("core" if kind=="core" else "neutral")
    if kind=="missing_restriction":
        m=replace(m,trading_restrictions={})
    report=run(m)
    original=report["envelope"]["strategy"]["strategy_decision"]
    result=study(report)
    assert report["envelope"]["strategy"]["strategy_decision"]==original
    assert set(result["scenarios"].values())=={original}
    assert result["pre_score_eligible"] == (kind=="neutral")
    if kind=="neutral":
        assert 0 <= result["new_stop_points"]-result["old_stop_points"] <= 4
        assert result["r31_final"]-result["r30_final"] == pytest.approx(
            result["new_stop_points"]-result["old_stop_points"])
    if kind=="missing_restriction":
        assert original not in {"BUY","BUY_SMALL"}
