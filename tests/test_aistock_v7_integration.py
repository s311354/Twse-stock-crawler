"""Regression coverage for AIStock's native v7 owner and paper boundaries."""
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

from aistock_twse_integration.les_v7_execution import execute_request
from aistock_twse_integration.les_v7_premarket import prepare_v7
from application.analysis_dataset import AnalysisDatasetBuilder
from infrastructure.storage.csv_repository import CsvRepository
from tests.test_v7_r25_pipeline import bound_market
from aistock_twse_integration.report_workspace import local_report_directory
from infrastructure.storage.report_evidence import STORE_NAME


def test_local_report_copy_includes_committed_wal_and_cleans_up(tmp_path):
    database = tmp_path / STORE_NAME
    with sqlite3.connect(database) as original:
        original.execute("PRAGMA journal_mode=WAL")
        original.execute("CREATE TABLE evidence (value TEXT)")
        original.execute("INSERT INTO evidence VALUES ('committed')")
        original.commit()
        assert Path(str(database) + "-wal").is_file()
        with local_report_directory(tmp_path) as directory:
            staged = directory / STORE_NAME
            assert directory != tmp_path
            with sqlite3.connect(staged.as_uri() + "?mode=ro", uri=True) as reader:
                assert reader.execute("SELECT value FROM evidence").fetchall() == [("committed",)]
        assert not staged.exists()
        assert original.execute("SELECT value FROM evidence").fetchall() == [("committed",)]
        with pytest.raises(RuntimeError, match="interrupted"):
            with local_report_directory(tmp_path) as directory:
                interrupted = directory / STORE_NAME
                raise RuntimeError("interrupted")
        assert not interrupted.exists()


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    with patch("tests.test_v7_r25_pipeline.AT", "2026-10-30T08:00:00Z"):
        market = bound_market("neutral")
    with patch("domain.les_v7.rule_baseline.current_source_baseline_version", return_value="V7_RULE_BASED_BASELINE_R26"):
        builder = AnalysisDatasetBuilder()
        decisions = builder.build_decisions(market, [[1, 1, 1, 1, .01]])
    root = tmp_path_factory.mktemp("aistock-v7")
    dataset = builder.project_decisions(decisions)
    dataset["PAE Model Version"] = "2.0.0"
    CsvRepository(root).write_analysis_dataset("test", dataset)
    path = root / "test_analysis_dataset.csv"
    frame = pd.read_csv(path, dtype={"證券代號": str}, float_precision="round_trip")
    adapted, securities, evidence = prepare_v7(frame, path, {}, 1_000_000.)
    assert json.loads(adapted.iloc[0]["LES v7 Report"])["schema"] == "daily-report-reference/v1"
    return path, frame, securities, evidence["2330"]


def test_owner_rebinds_native_r26_quota_and_retains_report_identity(prepared):
    path, frame, securities, evidence = prepared
    assert type(securities[0]).__name__ == "R26PortfolioSecurityV2"
    assert evidence["policyVersion"] == "V7_RULE_BASED_BASELINE_R26"
    assert evidence["authorization"]["authorized"]
    assert evidence["authorization"]["account"]["value"] == 1_000_000.
    _, _, other = prepare_v7(frame.copy(), path, {}, 50_000.)
    assert other["2330"]["reportId"] == evidence["reportId"]
    assert other["2330"]["authorization"]["account_sha256"] != evidence["authorization"]["account_sha256"]
    assert other["2330"]["authorization"]["indicative_shares"] < evidence["authorization"]["indicative_shares"]


def request(prepared):
    path, _, _, evidence = prepared
    price = evidence["plan"]["band"][1]
    return dict(evidence=evidence, dataset_file=str(path), now="2026-11-02T01:10:00+00:00",
                maximum_shares=10, quote=dict(symbol="2330", timestamp="2026-11-02T01:10:00+00:00",
                                             price=price, bid=price, ask=price, open=price),
                portfolio=dict(value=1_000_000., available_cash=900_000., capacity_weight=.25))


def test_paper_execution_revalidates_native_plan_quote_cash_and_hash(prepared):
    payload = request(prepared)
    with patch("aistock_twse_integration.les_v6_execution.next_sessions", return_value=["2026-10-30", "2026-11-02"]):
        result = execute_request(payload)
        assert result["action"] == "ELIGIBLE" and 0 < result["shares"] <= 10
        damaged = deepcopy(payload)
        damaged["quote"]["open"] = payload["evidence"]["plan"]["band"][1] + 10
        with pytest.raises(ValueError, match="V7_OPEN_OUTSIDE_ENTRY_BAND"):
            execute_request(damaged)
        damaged = deepcopy(payload)
        damaged["evidence"]["reportId"] = "0" * 64
        with pytest.raises(ValueError, match="V7_REPORT_BINDING_MISMATCH"):
            execute_request(damaged)
        damaged = deepcopy(payload)
        damaged["quote"]["timestamp"] = "2026-11-02T01:00:00+00:00"
        with pytest.raises(ValueError, match="STALE_OR_MISSING_QUOTE"):
            execute_request(damaged)
        damaged = deepcopy(payload)
        damaged["portfolio"]["available_cash"] = 0
        with pytest.raises(ValueError, match="V7_ZERO_CAPACITY"):
            execute_request(damaged)


def test_owner_rejects_changed_csv_native_projection(prepared):
    path, frame, _, _ = prepared
    damaged = frame.copy()
    damaged.loc[0, "收盤"] += 1000
    with pytest.raises(ValueError):
        prepare_v7(damaged, path, {}, 1_000_000.)


def test_owner_preserves_separate_valuation_field_lineage(prepared):
    path, frame, _, _ = prepared
    frame = frame.copy()
    frame["Valuation Model Status"] = "COMPLETE"
    frame["Valuation Model Version"] = "les-v5-valuation-test"
    for field in ("Valuation Confidence", "Bear Case Expected CAGR", "Base Case Expected CAGR",
                  "Bull Case Expected CAGR", "Base Case Fair Value", "Bear Case Fair Value",
                  "Bear Case Permanent Loss"):
        frame[field] = .1
    _, securities, _ = prepare_v7(frame, path, {}, 1_000_000.)
    assert type(securities[0]).__name__ == "R26PortfolioSecurityV2"


def test_owner_uses_exact_native_validation_tokens_without_skipping_account_checks(prepared):
    from application.daily_performance import DailyPerformance
    path, frame, _, _ = prepared
    probe = DailyPerformance()
    with probe.activate():
        _, _, evidence = prepare_v7(frame, path, {}, 50_000.)
    counters = probe.snapshot()["counters"]
    assert 1 <= counters["v7_report_full_validations"] <= 2
    assert counters["v7_report_validation_cache_hits"] >= 1
    assert evidence["2330"]["authorization"]["account"]["value"] == 50_000.


def test_owner_b1_confirms_reductions_cools_down_and_preserves_exit():
    from aistock_twse_integration.owner_research import apply_owner_erem
    from domain.strategies.expected_return_exit_b import DAILY_EREM_MODEL_VERSION
    dates = pd.bdate_range("2026-10-19", periods=9)
    frame = pd.DataFrame({"日期": dates.astype(str), "證券代號": ["2330"] * 9,
                          "EREM 分數": [50.] * 8 + [0.],
                          "EREM Model Version": [DAILY_EREM_MODEL_VERSION] * 9})
    apply_owner_erem(frame, {"2330": dict(buyDate=dates[0].date(), entryLesScore=50.,
                                         entryDecision="BUY_SMALL")}, pd)
    assert frame["EREM 決策訊號"].tolist() == [
        "HOLD_REVIEW", "HOLD_REVIEW", "HOLD_REVIEW", "REDUCE 30%",
        "HOLD_REVIEW", "HOLD_REVIEW", "HOLD_REVIEW", "REDUCE 30%", "EXIT"]


def test_owner_cli_emits_native_v7_snapshot(prepared, monkeypatch, capsys):
    from aistock_twse_integration import owner_research
    path, _, _, _ = prepared
    monkeypatch.setattr(owner_research, "parse_args", lambda: SimpleNamespace(
        crawler_root=path.parent, dataset=path, history_db=path.parent / "history.sqlite",
        market_type="13", industry="電子工業"))
    monkeypatch.setattr(owner_research, "load_request", lambda: dict(
        ownerId="local:test", account=dict(cash=1_000_000., positions=[]), persistence=[]))
    monkeypatch.setattr(owner_research, "load_history_sessions", lambda *_: 600)
    assert owner_research.main() == 0
    snapshot = json.loads(capsys.readouterr().out)
    assert snapshot["models"]["les"] == "7.0.0"
    assert snapshot["historyComplete"]
    assert snapshot["lines"][0]["lowEntry"]["v7Evidence"]["policyVersion"] == "V7_RULE_BASED_BASELINE_R26"
