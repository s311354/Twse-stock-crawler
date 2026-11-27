"""Synthetic observed retests; no ticker-specific scoring or real order permission."""
from copy import deepcopy

import pytest

from domain.les_v7 import rule_score_r28 as old, rule_score_r29 as new
from domain.strategies.low_entry_v6_hybrid import ContextSelection
from tests.strategies.test_v7_rule_baseline import unit_features
from tests.strategies.test_v7_rule_score_r4 import CONFIG, plan


def inputs(**edits):
    features = dict(unit_features(), history_ready=True, market_ready=True,
        higher_low=False, no_new_low2=True, support_intact=True, undercut_reclaim=False,
        previous_swing_low=97., swing_low=95., support=95., atr14=2.,
        swing_low_confirmation_age=2., low=95., close=97., drawdown60=-.12, atr_expansion=1.)
    return dict(features, **edits)


def evaluate(features, context="REVERSAL"):
    args = (features, ContextSelection(context, ()), plan(), dict(spread=.003, adv=1e8))
    return [fn(*args, config=CONFIG, policy=policy()) for fn, policy in
            ((old.score_factors_r28, old.score_policy), (new.score_factors_r29, new.score_policy))]


@pytest.mark.parametrize("context", ["REVERSAL", "TREND_PULLBACK", "NO_CLEAR_CONTEXT"])
@pytest.mark.parametrize("gap,bounce,expected", [(0., 2., .5), (.5, 1., .125), (1., 2., 0.)])
def test_one_bounded_existing_structural_slot_only(context, gap, bounce, expected):
    f = inputs(low=95. + gap, close=95. + gap + bounce)
    before = deepcopy(f)
    a, b = evaluate(f, context)
    la, lb = [r["score_evidence"] for r in (a, b)]
    ar, br = [{row["id"]: row for row in ledger["conditions"]} for ledger in (la, lb)]
    key = "structure:low_structure"
    assert ar[key]["fraction"] == 0.
    assert br[key]["fraction"] == expected
    assert {k for k in ar if ar[k] != br[k]} == ({key} if expected else set())
    assert lb["formal_score"] == pytest.approx(la["formal_score"] + expected * br[key]["weight"])
    assert lb["formal_score"] == pytest.approx(sum(x["earned_points"] for x in lb["conditions"]))
    assert lb["formal_score"] == pytest.approx(sum(x["earned"] for x in b["factor_budgets"].values()))
    assert sum(x["budget"] for x in b["factor_budgets"].values()) == pytest.approx(100.)
    assert lb["available_weight"] == la["available_weight"] and f == before


@pytest.mark.parametrize("edits", [
    dict(swing_low_confirmation_age=0), dict(swing_low_confirmation_age=21),
    dict(swing_low_confirmation_age=1.5), dict(swing_low_confirmation_age=None),
    dict(support_intact=False), dict(no_new_low2=False), dict(history_ready=False), dict(market_ready=False),
    dict(drawdown60=-.05), dict(drawdown60=None), dict(low=94.99), dict(close=95.),
    dict(support=94.), dict(atr14=0.), dict(atr14=None), dict(previous_swing_low=None),
    dict(score_availability={"swing_low_confirmation_age": False}), dict(score_availability={"low": False}),
    # A complete higher-low confirmation already earns the entire slot.
    dict(previous_swing_low=93., higher_low=True)])
def test_retest_cannot_replace_missing_broken_or_existing_stronger_confirmation(edits):
    a, b = evaluate(inputs(**edits))
    assert a["score_evidence"]["conditions"] == b["score_evidence"]["conditions"]
    assert a["factor_budgets"] == b["factor_budgets"]


def test_confirmed_current_floor_retest_is_not_an_alternative_leadership_base_or_config_override():
    a, b = evaluate(inputs(), "LEADERSHIP_CONTINUATION")
    assert a["score_evidence"]["conditions"] == b["score_evidence"]["conditions"]
    config = new.score_policy()
    config["floor_retest"]["max_fraction"] = 1.
    with pytest.raises(ValueError, match="V7_R29_SCORE_POLICY_MISMATCH"):
        new.score_factors_r29(inputs(), ContextSelection("REVERSAL", ()), plan(),
                              dict(spread=.003, adv=1e8), config=CONFIG, policy=config)
