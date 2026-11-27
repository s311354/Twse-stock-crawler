"""Unlisted historical slots are not model decisions; no policy time bypass."""
from dataclasses import replace
from unittest.mock import patch

import pytest

from application.analysis_dataset import AnalysisDatasetBuilder
from application.daily_stock import PER_STOCK_SEQUENCES
from application.low_entry_v7_daily import build_daily_v7, daily_report
from application.market_history import MarketHistoryAssembler
from infrastructure.daily_parallel import DailyProcessExecutor
from tests.strategies.test_daily_v6_pipeline import daily_market
from tests.test_v7_r25_pipeline import bound_market


def with_empty_slots(market):
    values = {name: ["", getattr(market, name)[0], ""] if name in ("stock_numbers", "stock_names")
              else [[], getattr(market, name)[0], []] for name in PER_STOCK_SEQUENCES}
    values["stock_numbers"] = ["", "2330", "9999"]
    return replace(market, **values, stock_count=3)


def test_empty_slots_have_no_report_policy_score_or_execution_permission():
    market = with_empty_slots(replace(daily_market(), entry_model="v7",
        les_v7_native_evidence=True, les_v7_rule_baseline=True, les_v7_source_repair=True,
        fallback_date="2025-06-02"))
    histories = [MarketHistoryAssembler().build(market, i) for i in (0, 2)]
    result = build_daily_v7(histories)
    assert len(result) == 2
    for _, row in result.iterrows():
        assert row["LES v7 Decision"] == "DATA_INSUFFICIENT"
        assert row["Risk Reasons"] == "NO_VALID_MARKET_HISTORY"
        assert row["Quality Gate"] == row["Risk Gate"] == row["Liquidity Status"] == "UNKNOWN"
        assert row["LES v7 Report"] is None and row["LES v7 Score"] is None
        assert row["LES Parameter Version"] is None
        assert not row["LES v7 Execution Eligible"] and row["建議股數"] == 0


@pytest.mark.parametrize("mode", ["serial", "legacy", "spawn"])
def test_empty_slots_preserve_valid_native_r26_decision_and_alignment(mode):
    # Genuine native source/gate/PAE evaluation on a synthetic issuer. Keep the
    # batch's actual requested bar date identical when adding empty slots.
    with patch("tests.test_v7_r25_pipeline.AT", "2026-10-30T08:00:00Z"):
        market = bound_market()
    builder = AnalysisDatasetBuilder(optimized_daily=mode != "legacy",
        stock_executor=DailyProcessExecutor(2) if mode == "spawn" else None)
    expected = builder.build_decisions(market, [[1, 1, 1, 1, .01]])
    actual = builder.build_decisions(with_empty_slots(market), [[1, 1, 1, 1, .01]] * 3)
    assert len(actual) == len(expected) == 1
    # The comparison-source proof records the expanded universe/exclusions;
    # every scalar score, decision, gate, cap and provenance field stays equal.
    assert tuple(f for f in actual[0].fields if f.name != "LES v7 Report") == tuple(
        f for f in expected[0].fields if f.name != "LES v7 Report")
    assert actual[0].value("證券代號") == "2330"


def test_nonempty_history_still_rejects_unavailable_quality_policy():
    market = replace(daily_market(), entry_model="v7", les_v7_native_evidence=True,
        les_v7_rule_baseline=True, les_v7_source_repair=True,
        signal_dates={"2330": "2025-06-02T13:30:00+08:00"})
    history = MarketHistoryAssembler().build(market, 0)
    assert not history.empty
    for evaluate in (daily_report, lambda history: build_daily_v7([history])):
        with pytest.raises(ValueError, match="QUALITY_POLICY_NOT_AVAILABLE_AT_CUTOFF"):
            evaluate(history)
