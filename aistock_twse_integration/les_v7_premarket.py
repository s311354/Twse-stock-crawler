"""AIStock owner adaptation through the native v7 report and PAE boundaries."""
from __future__ import annotations

import datetime as dt
import json
import time

from application.daily_work import DailyWorkContext
from application.low_entry_v7_daily import _project_validated_report
from application.portfolio_allocation_v2 import PortfolioAllocationV2Pipeline
from application.portfolio_contracts import PortfolioRuntimeContext
from application.strategy_contracts import StrategyDecisionAssembler
from application.v7_report_input import read_v7_report_json
from domain.les_v7.allocation import authorize_candidate
from domain.les_v7.contracts import identity
from domain.model_contracts import FieldSource, StrategyDecision
from domain.models import PortfolioPosition
from infrastructure.storage.report_evidence import ReportEvidenceReader
from infrastructure.storage.valuation_source_verification import valuation_history_verifier_scope, verify_report_valuation_sources
from .report_workspace import local_report_directory
from .research_progress import progress


def prepare_v7(frame, dataset_path, positions, cash):
    """Verify immutable reports, derive owner quotas, then run native PAE input checks."""
    frame = frame.copy(deep=True)
    equity = cash + sum(item["shares"] * item["currentPrice"] for item in positions.values())
    holdings = tuple(PortfolioPosition(symbol=code, shares=item["shares"])
                     for code, item in positions.items())
    context = PortfolioRuntimeContext(account_equity=equity, current_cash=cash,
                                      positions=holdings, default_sector="ELEC")
    pipeline = PortfolioAllocationV2Pipeline()
    assembler = StrategyDecisionAssembler()
    securities, evidence = [], {}
    with (DailyWorkContext(("aistock-owner-v7",)).activate(),
          local_report_directory(dataset_path.parent) as directory,
          ReportEvidenceReader(directory) as reader,
          valuation_history_verifier_scope() as verifier):
        total = len(frame.index)
        last_progress = time.monotonic()
        progress("VERIFY_REPORTS", 0, total)
        for completed, (index, row) in enumerate(frame.iterrows(), 1):
            code = str(row["證券代號"])
            reference = json.loads(row["LES v7 Report"])
            # The public native input boundary retains only successful proof
            # tokens for exact immutable bytes inside this owner job. Every
            # parse is detached, and changed account/report bytes revalidate.
            report = read_v7_report_json(json.dumps(reader.resolve(reference),
                ensure_ascii=False, sort_keys=True, allow_nan=False))
            verify_report_valuation_sources(report, verifier=verifier)
            report_id = identity(report)
            if report["symbol"] != code or report["signal_date"] != str(row["日期"])[:10]:
                raise ValueError("V7_REPORT_IDENTITY_OR_DATE_MISMATCH")
            original = _project_validated_report(report, include_report=False)
            for key, value in original.items():
                if StrategyDecisionAssembler._normalize_value(row.get(key)) != value:
                    raise ValueError("V7_CSV_PROJECTION_MISMATCH=" + key)
            if not code.isdigit() or not 4 <= len(code) <= 6:
                if report["envelope"]["strategy"]["strategy_decision"] in {"BUY", "BUY_SMALL"}:
                    raise ValueError("V7_UNSUPPORTED_EXECUTABLE_SECURITY")
                progress("VERIFY_REPORTS", completed, total)
                continue
            account = dict(value=equity, available_cash=cash, intended_weight=.25, capacity_weight=.25,
                           positions=[dict(symbol=key, shares=value["shares"]) for key, value in positions.items()],
                           as_of=report["envelope"]["event"]["cutoff_at"])
            report["pae_authorization"] = authorize_candidate(report, account)
            report = read_v7_report_json(json.dumps(report,
                ensure_ascii=False, sort_keys=True, allow_nan=False))
            projected = _project_validated_report(report)
            typed_row = row.copy()
            for key, value in projected.items():
                typed_row[key] = value
            at = dt.datetime.fromisoformat(report["envelope"]["event"]["cutoff_at"])
            decision = StrategyDecision("daily_analysis_v1", at, tuple(
                assembler._build_field(name=key, raw_value=value, row=typed_row,
                    evaluated_at=at, market_at=at, base_at=at, extended_at=at,
                    base_source=FieldSource.UNKNOWN, has_fundamental_snapshot=False)
                for key, value in typed_row.items()))
            security = pipeline.verified_security(decision, context, position=next(
                (item for item in holdings if item.symbol == code), None))
            securities.append(security)
            for key, value in projected.items():
                # Keep only the original CAS reference in the whole-universe
                # frame. Full report bodies are needed only for this row's
                # native validation, not for the compact owner snapshot.
                if key == "LES v7 Report":
                    continue
                if key not in frame.columns:
                    frame[key] = None
                frame.at[index, key] = value
            authorization = report["pae_authorization"]
            plan = report["diagnostics"].get("reference_plan")
            evidence[code] = dict(modelVersion="7.0.0", parameterVersion=report["parameter_version"],
                reportReference=reference, reportId=report_id,
                authorization=authorization, decision=report["envelope"]["strategy"]["strategy_decision"],
                score=report["envelope"]["score"]["final_score"], plan=plan,
                gateStates={item["gate_id"]: item["state"] for item in report["diagnostics"]["gate_receipts"]},
                reasons=report["envelope"]["strategy"]["reason_codes"],
                policyVersion=(report["diagnostics"].get("rule_baseline") or {}).get("policy", {}).get("policy_version"))
            if completed % 10 == 0 or completed == total or time.monotonic() - last_progress >= 5:
                progress("VERIFY_REPORTS", completed, total)
                last_progress = time.monotonic()
    return frame, securities, evidence
