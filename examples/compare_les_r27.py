"""Offline native R26/R27 (optionally R28) comparison; no source, quota or order writes."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from application.low_entry_v7_daily import daily_input_outcome
from application.replay_contracts import digest
from domain.les_v7.contracts import GateReceipt, identity, timestamp
from domain.les_v7.decision import vetoes
from domain.les_v7.plan_r19 import plan_from_record
from domain.les_v7.policy_r26 import BASELINE_VERSION as R26
from domain.les_v7.policy_r27 import BASELINE_VERSION as R27
from domain.les_v7.report import validate_report
from domain.les_v7.rule_baseline import baseline_policy, score_baseline
from infrastructure.research_archive import write_once
from infrastructure.storage.report_evidence import ReportEvidenceReader


def compare(report, *, include_r28=False):
    validate_report(report)
    d, e = report["diagnostics"], report["envelope"]
    old = d["rule_baseline"]
    if old["policy"]["policy_version"] != R26:
        raise ValueError("R27_REQUIRES_NATIVE_R26_CONTROL")
    new = baseline_policy(old["policy"]["market"], version=R27)
    controls = ("source_policy", "quality_policy", "reference_policy", "valuation_policy",
                "valuation_input_policy", "entry_admission_policy", "unified_technical_policy",
                "native_risk_limits", "tactical_risk_limits", "native_open_slot_policy")
    for key in controls:
        if new[key] != old["policy"][key]:
            raise ValueError("R27_COMPARISON_CONTROLS_CHANGED:" + key)
    plan = plan_from_record(d["reference_plan"])
    gates = [GateReceipt(**dict(g, reasons=tuple(g["reasons"]), input_ids=tuple(g["input_ids"]),
        proof_record_ids=tuple(g["proof_record_ids"]))) for g in d["gate_receipts"]]
    risk = d["execution_assessment"]
    risks = list(vetoes(d["features"])) + [g.gate_id+"_FAIL" for g in gates if g.state == "FAIL"]
    if risk["state"] == "FAIL":
        risks.append("EXECUTION_FAIL")
    output = {}
    variants = [("r26", old["policy"]), ("r27", new)]
    if include_r28:
        from domain.les_v7.rule_score_r28 import BASELINE_VERSION as R28
        candidate = baseline_policy(old["policy"]["market"], version=R28)
        if candidate["predecessor_policy_id"] != identity(new):
            raise ValueError("R28_PREDECESSOR_MISMATCH")
        if any(candidate[key] != new[key] for key in controls):
            raise ValueError("R28_COMPARISON_CONTROLS_CHANGED")
        variants.append(("r28", candidate))
    for name, policy in variants:
        calc = score_baseline(dict(old, policy=policy, policy_id=identity(policy)), plan=plan,
            quality=d["quality"], gates=gates, native_features=d["features"], risks=risks,
            standard=bool(plan and risk["state"] == "PASS"), starter_gate=d["starter_gate"],
            confirmed_gate=d["confirmed_gate"], execution_assessment=risk,
            valuation_receipt=d["native_evidence"]["produced_receipts"].get("VALUATION"),
            entry_binding=d["gate_bindings"]["SAFETY"])
        score, decision = daily_input_outcome(calc["score"], calc["decision"],
            errors=d.get("daily_input_errors", ()))
        route = calc["r19_route_evaluation"]
        if name == "r26" and (score["final_score"] != e["score"]["final_score"]
                or decision != e["strategy"]["strategy_decision"]
                or identity(calc["score_evidence"]) != identity(old["score_evidence"])
                or identity(route) != identity(d["r19_route_evaluation"])):
            raise ValueError("R26_CONTROL_REPRODUCTION_MISMATCH")
        output[name] = dict(score=score, decision=decision, unknowns=route["source_unknowns"],
            vetoes=calc["technical_vetoes"], plan_state=route["plan_state"],
            admission_state=calc["entry_admission"]["state"],
            valuation_reason=calc["entry_admission"]["valuation"]["reason"])
        if name == "r28":
            output[name].update(policy_sha256=identity(policy), ledger_sha256=identity(calc["score_evidence"]),
                nominal_penalties=route["nominal_penalties"][route["selected_route"].lower()],
                applied_penalties=calc["penalties"])
    return dict(symbol=report["symbol"], signal_date=report["signal_date"], cutoff=e["event"]["cutoff_at"],
        report_sha256=digest(report), candidate_policy_sha256=identity(new),
        temporal_counterfactual=any(timestamp(e["event"]["cutoff_at"]) < timestamp(p["available_at"])
                                    for _, p in variants),
        gate_states={g.gate_id:g.state for g in gates}, quality=d["quality"]["status"],
        daily_input_errors=d.get("daily_input_errors", []), has_plan=plan is not None, **output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--symbols", nargs="+")
    p.add_argument("--r28", action="store_true", help="Also evaluate the later R28 research candidate")
    args = p.parse_args()
    source = json.loads(args.source.read_text())
    refs = source["reports"] + source.get("stale_reports", [])
    symbols = [r["symbol"] for r in refs]
    if len(symbols) != len(set(symbols)):
        raise ValueError("R27_DUPLICATE_REPORT_SYMBOL")
    if args.symbols and not set(args.symbols) <= set(symbols):
        raise ValueError("R27_MISSING_SELECTED_SYMBOL")
    rows = []
    with ReportEvidenceReader(args.source.parent) as reader:
        for ref in refs:
            if args.symbols and ref["symbol"] not in args.symbols:
                continue
            rows.append(compare(reader.resolve(ref), include_r28=args.r28))
            ordinal = len(rows)
            if ordinal % 50 == 0:
                print(f"Validated {ordinal} reports", flush=True)
    if not rows:
        raise ValueError("R27_NO_REPORTS")
    summary = {v: dict(decisions=dict(Counter(r[v]["decision"] for r in rows)),
        final_zero=sum(r[v]["score"]["final_score"] == 0 for r in rows),
        final_missing=sum(r[v]["score"]["final_score"] is None for r in rows)) for v in (("r26", "r27", "r28") if args.r28 else ("r26", "r27"))}
    output = dict(schema="les-r26-r28-fixed-report-review/v1" if args.r28 else "les-r26-r27-fixed-report-review/v1", source_bundle_id=digest(source),
        total=len(rows), source_recollected=False, new_authorizations=False, rows=rows, summary=summary)
    write_once(args.output, output)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
