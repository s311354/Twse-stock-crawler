"""Compare the deployed scorer/router with the frozen R29 control and independent 45-point arm.

This counterfactual uses archived plans and execution receipts. It does not
backdate a policy publication, rerun PAE, or create an order.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from application.low_entry_v7_daily import daily_input_outcome
from application.replay_contracts import digest
from domain.les_v7 import policy_r30
from domain.les_v7.contracts import identity
from domain.les_v7.rule_baseline import baseline_policy, score_baseline
from examples.research.compare_les_r29 import archived_route_inputs
from examples.research.compare_les_r30 import compare
from examples.research.review_les_r30 import eligible
from infrastructure.research_archive import write_once
from infrastructure.storage.report_evidence import ReportEvidenceReader


def verify(report, ref, expected):
    control = compare(report, ref)
    if control != expected:
        raise ValueError("R30_PAIRED_CONTROL_MISMATCH:" + ref["symbol"])
    fixed = baseline_policy(version=policy_r30.BASELINE_VERSION)
    prepared, args = archived_route_inputs(report, fixed)
    standard = bool(args["plan"] and args["execution_assessment"]["state"] == "PASS"
                    and control["gate_states"]["STRESS_RISK"] == "PASS")
    calc = score_baseline(prepared, standard=standard,
        **{k:v for k,v in args.items() if k not in {"selection","features","config","trigger"}})
    score, signal = daily_input_outcome(calc["score"], calc["decision"], errors=control["errors"])
    route = calc["r19_route_evaluation"]
    receipt = route["r30_starter"]
    arm = control["r30"]
    expected_signal = arm["decision"]
    if eligible(control):
        expected_signal = "BUY_SMALL" if arm["score"]["final_score"] >= 45. else "AVOID"
    checks = (score == arm["score"], signal == expected_signal,
        identity(calc["score_evidence"]) == arm["ledger_id"], receipt["total_cap"] == arm["cap"],
        (not control["errors"] and receipt["eligible_before_score"]) == arm["eligible_before_score"],
        route["source_state"] == control["source_state"], route["plan_state"] == control["plan_state"],
        route["source_unknowns"] == control["source_unknowns"], calc["technical_vetoes"] == control["vetoes"],
        calc["entry_admission"]["state"] == control["admission"],
        route["execution_assessment_id"] == control["execution_id"])
    if not all(checks):
        raise ValueError(f"R30_RELEASE_REGRESSION:{ref['symbol']}:{checks}")
    return dict(symbol=ref["symbol"], signal_date=ref["signal_date"], cutoff=control["cutoff"],
                report_sha256=ref["report_sha256"], account_sha256=control["account_sha256"],
                execution_id=control["execution_id"], r29=control["r29"]["decision"], r30=signal,
                score=score["final_score"], verified_starter=not control["errors"] and receipt["eligible_before_score"],
                total_cap=receipt["total_cap"])


def _chunk(items, directory):
    with ReportEvidenceReader(directory) as reader:
        return [verify(reader.resolve(ref), ref, expected) for ref, expected in items]


def build(source, paired, *, workers, manifest_id, expected_count):
    bundle = json.loads(source.read_bytes())
    paired = json.loads(paired.read_bytes())
    if (bundle["storage_schema"] != "daily-reports/v2" or digest(bundle) != manifest_id
            or paired["schema"] != "les-r30-paired-research/v1" or paired["source_bundle_id"] != manifest_id):
        raise ValueError("R30_RELEASE_SOURCE_MISMATCH")
    refs = bundle["reports"] + bundle.get("stale_reports", [])
    idx = {r["symbol"]:r for r in paired["rows"]}
    if (expected_count <= 0 or expected_count != len(refs) or expected_count != len(idx)
            or expected_count != len(paired["rows"]) or paired["population"] != expected_count
            or idx.keys() != {r["symbol"] for r in refs}):
        raise ValueError("R30_RELEASE_INCOMPLETE_UNIVERSE")
    pairs = [(r,idx[r["symbol"]]) for r in refs]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for chunk in pool.map(partial(_chunk, directory=source.parent), (pairs[i:i+12] for i in range(0,len(pairs),12))):
            rows.extend(chunk)
            print(f"Verified {len(rows)}/{len(refs)}", flush=True)
    return dict(schema="les-r30-release-comparison/v1", retrospective_only=True, new_authorizations=False,
        fills_observed=False, source_bundle_id=manifest_id, paired_id=digest(paired),
        policy_id=identity(baseline_policy(version=policy_r30.BASELINE_VERSION)), population=len(rows),
        decisions={k:dict(Counter(r[k] for r in rows)) for k in ("r29","r30")}, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("source","paired","output"):
        p.add_argument(arg, type=Path)
    p.add_argument("--manifest-id", required=True)
    p.add_argument("--expected-count", type=int, required=True)
    p.add_argument("--workers", type=int, choices=range(1,5), default=1)
    a = p.parse_args()
    result = build(a.source, a.paired, workers=a.workers, manifest_id=a.manifest_id, expected_count=a.expected_count)
    write_once(a.output, result)
    print(result["decisions"])
