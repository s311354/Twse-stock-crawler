"""Synthetic formula/budget checks. A research score is not an order or a fill."""
from copy import deepcopy

import pytest

from domain.les_v7 import rule_score_r29 as old, rule_score_r30 as new
from domain.strategies.low_entry_v6_hybrid import ContextSelection
from tests.strategies.test_v7_rule_baseline import unit_features
from tests.strategies.test_v7_rule_score_r4 import CONFIG, plan


def features(**edits):
    return dict(unit_features(), **dict(dict(rsi14=45., rsi_change=0., drawdown60=-.10), **edits))


def compare(f, context="REVERSAL"):
    args = (f, ContextSelection(context, ()), plan(), dict(spread=.003, adv=1e8))
    return [fn(*args, config=CONFIG, policy={"score_policy": policy()}) for fn, policy in
            ((old.score_factors_r29, old.score_policy), (new.score_factors_r30, new.score_policy))]


@pytest.mark.parametrize("context", ["REVERSAL", "TREND_PULLBACK", "NO_CLEAR_CONTEXT"])
@pytest.mark.parametrize("rsi,change,fraction", [(42.5, .5, .25), (45., 0., .5), (55., 1., .5)])
def test_one_existing_momentum_slot_with_capped_credit(context, rsi, change, fraction):
    f = features(rsi14=rsi, rsi_change=change, drawdown60=-.06)
    snapshot = deepcopy(f)
    a, b = compare(f, context)
    la, lb = (result["score_evidence"] for result in (a, b))
    ar, br = ({row["id"]: row for row in ledger["conditions"]} for ledger in (la, lb))
    slot = "momentum:rsi_recovery"
    assert {k for k in ar if ar[k] != br[k]} == {slot}
    assert br[slot]["fraction"] == pytest.approx(fraction)
    previous = ar[slot]["fraction"]
    assert br[slot]["sources"][-1]["previous_fraction"] == previous
    assert br[slot]["sources"][-1]["operands"]["rsi14"] == rsi
    assert lb["formal_score"] == pytest.approx(la["formal_score"] + (fraction - previous) * ar[slot]["weight"])
    assert lb["formal_score"] == pytest.approx(sum(x["earned"] for x in b["factor_budgets"].values()))
    assert sum(x["budget"] for x in b["factor_budgets"].values()) == pytest.approx(100.)
    assert lb["available_weight"] == la["available_weight"] and f == snapshot


@pytest.mark.parametrize("edits", [
    dict(history_ready=False), dict(rsi_cross40=False), dict(rsi_cross40=None), dict(rsi14=40.),
    dict(rsi14=55.01), dict(rsi_change=-.01), dict(drawdown60=-.0599), dict(drawdown60=-1.),
    dict(score_availability={"rsi_cross40": False}), dict(score_availability={"drawdown60": False}),
    dict(score_availability={"rsi14": False}), dict(score_availability={"rsi_change": False}),
    dict(rsi_change=float("nan")), dict(drawdown60=None), dict(rsi14=None), dict(rsi_change=5.)])
def test_no_credit_without_observed_held_reclaim_or_if_predecessor_is_stronger(edits):
    a, b = compare(features(**edits))
    assert a["score_evidence"]["conditions"] == b["score_evidence"]["conditions"]
    assert a["factor_budgets"] == b["factor_budgets"]


def test_leadership_is_not_a_drawdown_recovery_and_policy_cannot_be_overridden():
    a, b = compare(features(), "LEADERSHIP_CONTINUATION")
    assert a["score_evidence"]["conditions"] == b["score_evidence"]["conditions"]
    invalid = new.score_policy()
    invalid["rsi_reclaim"]["max_fraction"] = 1.
    with pytest.raises(ValueError, match="V7_R30_SCORE_POLICY_MISMATCH"):
        new.score_factors_r30(features(), ContextSelection("REVERSAL", ()), plan(), {}, config=CONFIG, policy=invalid)
