"""Replay the production R31 route on the complete fixed R30 archive. Never issue orders."""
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
from domain.les_v7.contracts import identity
from domain.les_v7.policy_r31 import BASELINE_VERSION
from domain.les_v7.rule_baseline import baseline_policy, score_baseline
from examples.research.compare_r30_selloff import study
from examples.research.compare_les_r29 import archived_route_inputs
from infrastructure.research_archive import write_once
from infrastructure.storage.report_evidence import ReportEvidenceReader


def verify(report, ref, expected):
    control = study(report)  # independently validates R30 and its frozen research arm
    d = report["diagnostics"]
    prepared, args = archived_route_inputs(report, baseline_policy(version=BASELINE_VERSION))
    states = {g.gate_id:g.state for g in args["gates"]}
    standard = bool(args["plan"] and args["execution_assessment"]["state"] == "PASS"
                    and states["STRESS_RISK"] == "PASS")
    calc = score_baseline(prepared, standard=standard,
        **{k:v for k,v in args.items() if k not in {"selection","features","config","trigger"}})
    score, signal = daily_input_outcome(calc["score"], calc["decision"], errors=d["daily_input_errors"])
    route = calc["r19_route_evaluation"]
    receipt = route["r31_starter"]
    checks = dict(control=all(control[k] == expected[k] for k in control),
        symbol=report["symbol"] == ref["symbol"] == expected["symbol"],
        source=ref["report_sha256"] == expected["report_sha256"],
        cutoff=report["envelope"]["event"]["cutoff_at"] == expected["cutoff"],
        account=report["pae_authorization"]["account_sha256"] == expected["account_id"],
        signal=signal == control["scenarios"]["30"], score=score["final_score"] == control["r31_final"],
        cap=receipt["total_cap"] == control["cap"], gates=states == expected["gate_states"],
        verified=(not d["daily_input_errors"] and receipt["eligible_before_score"]) == control["pre_score_eligible"],
        execution=route["execution_assessment_id"] == expected["execution_id"],
        routes=all(route[k] == expected[k] for k in ("source_state","source_unknowns","source_failures","plan_state")))
    if not all(checks.values()):
        raise ValueError(f"R31_RELEASE_MISMATCH:{ref['symbol']}:{checks}")
    return dict(symbol=ref["symbol"], r30=control["r30"], r31=signal, score=score["final_score"],
        cap=receipt["total_cap"], report_id=ref["report_sha256"], account_id=expected["account_id"],
        execution_id=expected["execution_id"])


def block(items, root):
    with ReportEvidenceReader(root) as reader:
        return [verify(reader.resolve(ref), ref, expected) for ref,expected in items]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest","paired","output"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, choices=range(1,5), default=2)
    a = p.parse_args()
    bundle, paired = (json.loads(path.read_bytes()) for path in (a.manifest,a.paired))
    mid = digest(bundle)
    if (mid != "750242ffd197d6a2ec015f7bab5912055973f92c2150cfac41eee1b0269d9f62"
            or paired["manifest_id"] != mid
            or digest(paired) != "df82b89859972327e48f595bb7284a5163a0efc87404870c324f2f339b731c4b"):
        raise ValueError("R31_SOURCE_MISMATCH")
    refs = bundle["reports"] + bundle.get("stale_reports", [])
    idx = {r["symbol"]:r for r in paired["rows"]}
    if not (len(refs) == len(idx) == len(paired["rows"]) == 436 and idx.keys() == {r["symbol"] for r in refs}):
        raise ValueError("R31_UNIVERSE_MISMATCH")
    items = [(r,idx[r["symbol"]]) for r in refs]
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for group in pool.map(partial(block,root=a.manifest.parent), (items[i:i+8] for i in range(0,len(items),8))):
            rows.extend(group)
    counts = {k:dict(Counter(r[k] for r in rows)) for k in ("r30","r31")}
    write_once(a.output, dict(schema="les-r31-release-comparison/v1", retrospective=True,
        fills_observed=False, new_authorizations=False, policy_id=identity(baseline_policy(version=BASELINE_VERSION)),
        source_id=mid, paired_id=digest(paired), population=len(rows), decisions=counts, rows=rows))
    print(counts)


if __name__ == "__main__":
    main()
