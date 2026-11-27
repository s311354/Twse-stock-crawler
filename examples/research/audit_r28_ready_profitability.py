"""Verify filing facts and tactical execution for the entire *pre-score* R28 cohort.

No ticker, score, return or winner filters. Read-only evidence, not a fill or
a new trading decision. The five native Quality fields come from the same
source-bound audit used for the residual-ledger review.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from application.replay_contracts import digest
from examples.compare_les_r27 import compare
from examples.research.audit_r27_profitability import FIELDS, audit_stock
from infrastructure.research_archive import write_once
from infrastructure.storage.report_evidence import ReportEvidenceReader, SCHEMA


def cohort(row):
    r = row["r28"]
    if (row["has_plan"] is not True or r["plan_state"] != "READY" or row["daily_input_errors"]
            or row["gate_states"].get("VALUATION") not in ("PASS", "FAIL")
            or r["vetoes"] or any(row["gate_states"].get(g) != "PASS" for g in
               ("DATA_INTEGRITY", "TRADING_STATUS", "SAFETY", "STRESS_RISK"))):
        return None
    if r["admission_state"] == "ALLOWED" and not r["unknowns"] and row["quality"] == "PASS":
        return "VERIFIED_TACTICAL_ADMISSION"
    if (r["admission_state"] == "UNKNOWN" and r["unknowns"] == ["QUALITY"]
            and row["quality"] == "DATA_INSUFFICIENT"):
        return "UNRESOLVED_QUALITY"
    return None


def bind_refs(comp, bundle):
    refs = bundle["reports"] + bundle.get("stale_reports", [])
    index = {r["symbol"]: r for r in refs}
    rows = comp["rows"]
    if (comp["schema"] != "les-r26-r28-fixed-report-review/v1" or comp["source_bundle_id"] != digest(bundle)
            or not len(refs) == len(index) == len(rows) == comp["total"]
            or set(index) != {r["symbol"] for r in rows}):
        raise ValueError("R28_AUDIT_UNIVERSE_MISMATCH")
    if any(index[r["symbol"]].get("schema") != SCHEMA or
           index[r["symbol"]]["report_sha256"] != r["report_sha256"] for r in rows):
        raise ValueError("R28_AUDIT_REPORT_REFERENCE_MISMATCH")
    return index


def build(bundle, comparison, mops_db):
    bundle_data = json.loads(bundle.read_bytes())
    comp = json.loads(comparison.read_bytes())
    index = bind_refs(comp, bundle_data)
    output = []
    with closing(sqlite3.connect(mops_db.resolve().as_uri() + "?mode=ro", uri=True)) as db, \
            ReportEvidenceReader(bundle.parent) as reader:
        db.row_factory = sqlite3.Row
        for row in comp["rows"]:
            group = cohort(row)
            if group is None:
                continue
            report = reader.resolve(index[row["symbol"]])
            if digest(compare(report, include_r28=True)) != digest(row):
                raise ValueError("R28_AUDIT_PAIRED_POLICY_MISMATCH")
            audited = audit_stock(report, row, db, mops_db.parent)
            d = report["diagnostics"]
            execution = d["execution_assessment"]
            if any(v["state"] != "PASS" for v in (
                execution["tactical"], execution["tactical"]["close"], execution["tactical"]["band"],
                execution["liquidity"],
            )):
                raise ValueError("R28_AUDIT_EXECUTION_RECEIPT_MISMATCH")
            output.append(dict(group=group, symbol=row["symbol"], cutoff=row["cutoff"],
                signal_date=row["signal_date"], report_sha256=row["report_sha256"],
                r28=dict(policy_sha256=row["r28"]["policy_sha256"], status=row["r28"]["decision"],
                    score=row["r28"]["score"], route_unknowns=row["r28"]["unknowns"],
                    admission_state=row["r28"]["admission_state"], gate_states=row["gate_states"]),
                filing=audited["filing"], fields=audited["fields"], margin_operands=audited["margin_operands"],
                native_quality=audited["native_quality"], execution=execution,
                plan=d["reference_plan"], original_receipts_validated=True))
            print(row["symbol"], group, flush=True)
    counts = {}
    for group in ("VERIFIED_TACTICAL_ADMISSION", "UNRESOLVED_QUALITY"):
        sub = [r for r in output if r["group"] == group]
        counts[group] = dict(issuers=len(sub), fields={
            k: dict(Counter(r["fields"][k]["status"] for r in sub)) for k in FIELDS})
    return dict(schema="verified-profit-and-tactical-plan-cohort/v1",
        source_bundle_id=digest(bundle_data), comparison_id=digest(comp), population=len(index),
        cohorts=counts, rows=output, new_observations=False, new_authorizations=False,
        fills_checked=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("bundle", "comparison", "mops_db", "output"):
        ap.add_argument(key, type=Path)
    a = ap.parse_args()
    result = build(a.bundle, a.comparison, a.mops_db)
    write_once(a.output, result)
    print(json.dumps(result["cohorts"]))


if __name__ == "__main__":
    main()
