"""Revalidate an AIStock paper proposal against frozen native v7 evidence."""
from __future__ import annotations

import datetime as dt
import json
import math
import os
from pathlib import Path
import sys

from domain.les_v7.contracts import identity
from domain.les_v7.plan_r19 import evaluate_entry, plan_from_record
from domain.les_v7.report import validate_report
from infrastructure.storage.report_evidence import ReportEvidenceReader
from infrastructure.storage.valuation_source_verification import verify_report_valuation_sources


def execute_request(payload):
    evidence, quote, account = payload["evidence"], payload["quote"], payload["portfolio"]
    with ReportEvidenceReader(Path(payload["dataset_file"]).parent) as reader:
        report = reader.resolve(evidence["reportReference"])
    if identity(report) != evidence["reportId"]:
        raise ValueError("V7_REPORT_BINDING_MISMATCH")
    if (report["parameter_version"] != evidence["parameterVersion"]
            or report["envelope"]["strategy"]["strategy_decision"] != evidence["decision"]
            or report["envelope"]["score"]["final_score"] != evidence["score"]
            or identity(report["diagnostics"]["reference_plan"]) != identity(evidence["plan"])):
        raise ValueError("V7_REPORT_BINDING_MISMATCH")
    verify_report_valuation_sources(report)
    report["pae_authorization"] = evidence["authorization"]
    validate_report(report)
    authorization = report["pae_authorization"]
    if authorization["authorized"] is not True:
        raise ValueError("V7_ACCOUNT_QUOTA_REQUIRED")
    instant = dt.datetime.fromisoformat(payload["now"])
    local = instant.astimezone(dt.timezone(dt.timedelta(hours=8)))
    from .les_v6_execution import next_sessions
    next_sessions(report["signal_date"], local.date().isoformat())
    if not dt.time(9) <= local.time() <= dt.time(13, 30):
        raise ValueError("V7_OUTSIDE_EXECUTION_WINDOW")
    quoted = dt.datetime.fromisoformat(quote["timestamp"])
    if not 0 <= (instant - quoted).total_seconds() <= 60:
        raise ValueError("STALE_OR_MISSING_QUOTE")
    if quote["symbol"] != report["symbol"]:
        raise ValueError("V7_REPORT_BINDING_MISMATCH")
    price, bid, ask = (float(quote[key]) for key in ("price", "bid", "ask"))
    if not all(math.isfinite(value) and value > 0 for value in (price, bid, ask)) or bid > ask:
        raise ValueError("V7_INVALID_BOOK")
    price = max(price, ask)
    if (ask - bid) / ((ask + bid) / 2) > .005:
        raise ValueError("SPREAD_TOO_WIDE")
    plan = plan_from_record(report["diagnostics"]["reference_plan"])
    policy = report["diagnostics"]["rule_baseline"]["policy"]["reference_policy"]
    opening = float(quote["open"])
    if not math.isfinite(opening) or not plan.band[0] <= opening <= plan.band[1]:
        raise ValueError("V7_OPEN_OUTSIDE_ENTRY_BAND")
    checked = evaluate_entry(plan, price, policy,
                             starter=report["envelope"]["strategy"]["strategy_decision"] == "BUY_SMALL")
    if checked["state"] != "PASS":
        raise ValueError("V7_CURRENT_ENTRY_PLAN_FAIL")
    shares = min(math.floor(authorization["indicative_shares"] * min(1., account["value"] / authorization["account"]["value"])),
                 int(payload["maximum_shares"]),
                 math.floor(account["available_cash"] / (price * 1.001425)),
                 math.floor(account["value"] * account["capacity_weight"] / (price * 1.001425)))
    if shares < 1:
        raise ValueError("V7_ZERO_CAPACITY")
    return dict(action="ELIGIBLE", shares=shares, reference_price=price, stop_price=plan.stop,
                target_price=plan.target, reason="V7_PAPER_EXECUTION_PASS")


def main():
    if os.environ.get("AISTOCK_EXECUTION_HANDSHAKE") == "1":
        print("AISTOCK_EXECUTION_READY", file=sys.stderr, flush=True)
    try:
        raw = sys.stdin.buffer.read(512 * 1024 + 1)
        if len(raw) > 512 * 1024:
            raise ValueError("V7_INPUT_TOO_LARGE")
        result = execute_request(json.loads(raw))
    except (ValueError, KeyError, TypeError, OSError, ArithmeticError) as error:
        reason = str(error)
        result = dict(action="SKIP", shares=0, reason=reason if reason.replace("_", "").isalnum()
                      and reason.isupper() and len(reason) < 100 else "V7_EXECUTION_VALIDATION_FAILED")
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
