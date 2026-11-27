"""Offline, source-bound R29 profitability/plan audit. Never computes an order."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from functools import partial
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from application.replay_contracts import canonical_json, digest
from domain.les_v7.policy_r29 import BASELINE_VERSION
from domain.les_v7.report import validate_report
from examples.research.audit_r27_profitability import FIELDS, audit_stock
from infrastructure.research_archive import write_once
from infrastructure.storage.daily_candidate_archive import SCHEMA as CANDIDATES, build_candidate
from infrastructure.storage.report_bundle_stream import _JsonStream
from infrastructure.storage.report_evidence import MAX_REPORT_BYTES, SCHEMA, ReportEvidenceReader


def cohort(candidate):
    """No ticker, rank or score threshold. Include Quality-only blockers and both routes."""
    route = candidate["r19"]["route_evaluation"]
    if route["r29_starter"]["eligible_before_score"]:
        return "TACTICAL_PRE_SCORE_ELIGIBLE"
    if route["selected_route"] == "CORE" and candidate["decision"] == "BUY":
        return "CORE_ADMITTED"
    gates = {g["gate_id"]: g["state"] for g in candidate["gate_receipts"]}
    if (route["source_state"] == "UNKNOWN" and route["source_unknowns"] == ["QUALITY"]
            and route["plan_state"] == "READY" and not route["source_failures"]
            and candidate["decision"] == "DATA_INSUFFICIENT" and candidate["quality"]["status"] != "PASS"
            and not candidate["r19"]["plan"] is None and gates.get("VALUATION") in {"PASS", "FAIL"}
            and all(gates.get(k) == "PASS" for k in ("DATA_INTEGRITY", "TRADING_STATUS", "SAFETY", "STRESS_RISK"))):
        return "QUALITY_ONLY_BLOCKER"
    return None


def select_archive(path, refs, *, all_fields=False):
    """Stream the publisher's canonical v1 envelope and validate its content ID BEFORE using any row."""
    dates = sorted({r["signal_date"] for r in refs.values()})
    meta = dict(schema=CANDIDATES, model="low_entry_score_v7", signal_dates=dates,
                candidate_count=len(refs), candidates=[])
    empty = canonical_json(meta)
    before, after = empty.split('"candidates":[]', 1)
    start, end = before + '"candidates":[', ']' + after
    sha = hashlib.sha256(start.encode())
    seen, selected, population = set(), {}, []
    with path.open("rb") as stream:
        # Hash all actual candidate contents, bind count/scope plus all trailing metadata.
        tail = (end[:-1] + ',"snapshot_id":' + canonical_json(path.stem) + '}').encode()
        if (stream.read(len(start.encode())) != start.encode() or stream.seek(0, 2) < len(tail)):
            raise ValueError("R29_ARCHIVE_ENVELOPE_MISMATCH")
        stream.seek(-len(tail), 2)
        if stream.read() != tail:
            raise ValueError("R29_ARCHIVE_ENVELOPE_MISMATCH")
        stream.seek(0)
        rows = _JsonStream(stream, 1024*1024, MAX_REPORT_BYTES).records({"candidates"})
        for row in rows:
            symbol = row["symbol"]
            ref = refs.get(symbol)
            if (symbol in seen or ref is None or row["report_reference"] != ref
                    or any(row[k] != ref[k] for k in ("symbol", "signal_date", "report_sha256", "parameter_version"))
                    or row["r19"]["policy"]["policy_version"] != BASELINE_VERSION):
                raise ValueError("R29_ARCHIVE_REPORT_SCOPE_MISMATCH")
            if seen:
                sha.update(b",")
            sha.update(canonical_json(row).encode())
            seen.add(symbol)
            group = cohort(row)
            population.append(dict(symbol=symbol, signal_date=row["signal_date"], cutoff=row["cutoff_at"],
                report_sha256=ref["report_sha256"], decision=row["decision"], quality=row["quality"]["status"],
                reason_codes=row["quality"]["reason_codes"], group=group))
            if group or all_fields:
                selected[symbol] = (group, digest(row), row["erem"])
    sha.update(end.encode())
    if sha.hexdigest() != path.stem or seen != refs.keys():
        raise ValueError("R29_ARCHIVE_CONTENT_ID_OR_POPULATION_MISMATCH")
    return selected, population


def audit_native(report, ref, group, projected_id, erem, db, root):
    validate_report(report)
    candidate = build_candidate(report, ref, erem)
    if digest(candidate) != projected_id or cohort(candidate) != group:
        raise ValueError("R29_CANDIDATE_PROJECTION_NOT_NATIVE")
    d = report["diagnostics"]
    route = d["r19_route_evaluation"]
    row = dict(symbol=ref["symbol"], signal_date=ref["signal_date"], report_sha256=ref["report_sha256"],
        cutoff=candidate["cutoff_at"], quality=d["quality"]["status"], daily_input_errors=d.get("daily_input_errors", []),
        # Legacy audit_stock carries labels only; inputs here come from native R29, never an R26/R27 comparator.
        r27=dict(decision=candidate["decision"], unknowns=route["source_unknowns"]))
    result = audit_stock(report, row, db, root, independent_fields=True)
    execution = d["execution_assessment"]
    branch = execution["core" if group == "CORE_ADMITTED" else "tactical"]
    if group and (row["daily_input_errors"] or not d["reference_plan"]
            or route["execution_assessment_id"] != execution["assessment_id"]
            or any(r["state"] != "PASS" for r in (branch, branch["band"], branch["close"], execution["liquidity"]))):
        raise ValueError("R29_EXECUTION_RECEIPT_MISMATCH")
    return dict(group=group or "OTHER_NATIVE_CANDIDATE", symbol=row["symbol"], signal_date=row["signal_date"], cutoff=row["cutoff"],
        report_sha256=ref["report_sha256"], candidate_id=candidate["candidate_id"], decision=candidate["decision"],
        score=candidate["score"]["final_score"], policy_id=d["rule_baseline"]["policy_id"],
        fields=result["fields"], filing=result["filing"], margin_operands=result["margin_operands"],
        native_quality=result["native_quality"], gate_states={g["gate_id"]:g["state"] for g in d["gate_receipts"]},
        route_unknowns=route["source_unknowns"], plan=d["reference_plan"], execution=execution,
        account_authorization=candidate["account_authorization"], fill_observation=candidate["fill_observation"])


def _audit_chunk(batch, *, mops_db, directory):
    with closing(sqlite3.connect(mops_db.resolve().as_uri()+"?mode=ro", uri=True)) as db, ReportEvidenceReader(directory) as reader:
        db.execute("BEGIN")
        db.row_factory = sqlite3.Row
        return [audit_native(reader.resolve(ref), ref, group, projected_id, erem, db, mops_db.parent)
                for ref, (group, projected_id, erem) in batch]


def build(bundle, snapshot, mops_db, *, all_fields=False, workers=1):
    manifest = json.loads(bundle.read_bytes())
    refs = manifest["reports"] + manifest.get("stale_reports", [])
    index = {r["symbol"]:r for r in refs}
    if (manifest.get("storage_schema") != "daily-reports/v2" or not refs or len(index) != len(refs)
            or any(r.get("schema") != SCHEMA or BASELINE_VERSION not in r["parameter_version"].split(":") for r in refs)):
        raise ValueError("R29_IMMUTABLE_UNIVERSE_REQUIRED")
    selected, population = select_archive(snapshot, index, all_fields=all_fields)
    print(f"Bound {len(population)} rows; {len(selected)} require original filing verification", flush=True)
    results = []
    pairs = [(index[symbol], data) for symbol, data in selected.items()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch in pool.map(partial(_audit_chunk, mops_db=mops_db, directory=bundle.parent),
                              [pairs[i:i+8] for i in range(0, len(pairs), 8)]):
            results.extend(batch)
            print(f"Verified {len(results)}/{len(pairs)}", flush=True)
    return dict(schema="native-r29-profitability-execution/v2", source_bundle_id=digest(manifest),
        snapshot_id=snapshot.stem, population=len(population), selected=len(results),
        selection="ALL_ARCHIVED_SYMBOLS" if all_fields else "ALL_NATIVE_STARTERS_BEFORE_SCORE_OR_CORE_BUY_OR_READY_QUALITY_ONLY_BLOCKER",
        source_recollected=False, fills_verified=False, new_authorizations=False,
        quality_counts=dict(Counter(row["quality"] for row in population)),
        groups=dict(Counter(r["group"] for r in results)),
        field_counts={f:dict(Counter(r["fields"][f]["status"] for r in results)) for f in FIELDS},
        population_rows=population, rows=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("bundle", "candidate_snapshot", "mops_db", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--all-fields", action="store_true", help="Reconcile the five fields for every archived symbol")
    p.add_argument("--workers", type=int, choices=range(1,5), default=1)
    a = p.parse_args()
    result = build(a.bundle, a.candidate_snapshot, a.mops_db, all_fields=a.all_fields, workers=a.workers)
    write_once(a.output, result)
    print(json.dumps(result["groups"]), flush=True)


if __name__ == "__main__":
    main()
