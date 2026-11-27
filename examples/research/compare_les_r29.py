"""Compare three research arms on one complete retained daily universe; no new authorizations."""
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
from domain.les_v7 import research_starter_r29 as starter, rule_score_r28, rule_score_r29
from domain.les_v7.contracts import GateReceipt, identity
from domain.les_v7.decision import vetoes
from domain.les_v7.plan_r19 import plan_from_record
from domain.les_v7.report import validate_report
from domain.les_v7.routing_r19 import score_routes
from domain.les_v7.rule_baseline import CONFIG, baseline_policy, baseline_triggers
from domain.strategies.low_entry_v6_hybrid import ContextSelection, known_features
from examples.research.audit_r28_ready_profitability import bind_refs
from infrastructure.research_archive import write_once
from infrastructure.storage.report_evidence import ReportEvidenceReader


ARMS = ("r28", "r29_technical", "r29_starter")


def archived_route_inputs(report, policy):
    """Recover the archived native inputs; callers bind the report and policy first."""
    d = report["diagnostics"]
    old, native, execution = d["rule_baseline"], d["features"], d["execution_assessment"]
    prepared = dict(old, policy=policy, policy_id=identity(policy))
    s = prepared["selection"]
    selection = ContextSelection(s["selected_setup"], tuple((k,tuple(v.items())) for k,v in s["evidence"].items()))
    plan = plan_from_record(d["reference_plan"])
    gates = [GateReceipt(**dict(g, **{k:tuple(g[k]) for k in ("reasons", "input_ids", "proof_record_ids")}))
             for g in d["gate_receipts"]]
    status = next((g.state for g in gates if g.gate_id == "TRADING_STATUS"), None)
    features = known_features(prepared["features"])
    features["restricted"] = status == "FAIL" if status in {"PASS", "FAIL"} else None
    features["score_availability"] = dict(features.get("score_availability", {}), restricted=status in {"PASS", "FAIL"})
    risks = list(vetoes(native)) + [g.gate_id+"_FAIL" for g in gates if g.state == "FAIL"]
    if execution["state"] == "FAIL":
        risks.append("EXECUTION_FAIL")
    shared = dict(selection=selection, features=features, plan=plan, quality=d["quality"], gates=gates,
                  native_features=native, risks=risks, starter_gate=d["starter_gate"], confirmed_gate=d["confirmed_gate"],
                  valuation_receipt=d["native_evidence"]["produced_receipts"].get("VALUATION"),
                  entry_binding=d["gate_bindings"]["SAFETY"], config=CONFIG, execution_assessment=execution,
                  trigger=baseline_triggers(prepared))
    return prepared, shared


def compare(report, control):
    validate_report(report)
    d = report["diagnostics"]
    policy = baseline_policy(d["rule_baseline"]["policy"]["market"], version=rule_score_r28.BASELINE_VERSION)
    if (control["symbol"] != report["symbol"] or control["signal_date"] != report["signal_date"]
            or control["cutoff"] != report["envelope"]["event"]["cutoff_at"]
            or control["r28"]["policy_sha256"] != identity(policy)):
        raise ValueError("R29_REPORT_CONTROL_BINDING_MISMATCH")
    prepared, shared = archived_route_inputs(report, policy)
    features, selection, plan, native, gates, execution = (shared[k] for k in
        ("features", "selection", "plan", "native_features", "gates", "execution_assessment"))
    errors = d.get("daily_input_errors", [])
    row = dict(symbol=report["symbol"], cutoff=control["cutoff"], signal_date=report["signal_date"],
               report_sha256=control["report_sha256"], setup=selection.context,
               execution_assessment_id=execution["assessment_id"], quality=d["quality"]["status"],
               gate_states={g.gate_id:g.state for g in gates}, daily_input_errors=errors)
    for arm, module, scorer in (("r28", rule_score_r28, rule_score_r28.score_factors_r28),
                                ("r29_technical", rule_score_r29, rule_score_r29.score_factors_r29)):
        scored = scorer(features, selection, plan, native, config=CONFIG, policy=module.score_policy())
        calc = score_routes(prepared, scored=scored, **shared)
        score, decision = daily_input_outcome(calc["score"], calc["decision"], errors=errors)
        route = calc["r19_route_evaluation"]
        arm_data = row[arm] = dict(score=score, decision=decision, ledger_sha256=identity(calc["score_evidence"]))
        if arm == "r28":
            checks = dict(**arm_data, unknowns=route["source_unknowns"], vetoes=calc["technical_vetoes"],
                          plan_state=route["plan_state"], admission_state=calc["entry_admission"]["state"],
                          valuation_reason=calc["entry_admission"]["valuation"]["reason"], applied_penalties=calc["penalties"],
                          nominal_penalties=route["nominal_penalties"][route["selected_route"].lower()])
            if any(control["r28"][k] != v for k,v in checks.items()):
                raise ValueError("R29_CONTROL_DID_NOT_REPRODUCE:" + row["symbol"])
        else:
            row["r29_starter"] = starter.assess(calc, score=score, decision=decision, input_errors=errors)
            row.update(source_state=route["source_state"], unknowns=route["source_unknowns"], plan_state=route["plan_state"],
                       drawdown60=features.get("drawdown60"), industry_status=features.get("industry_status"),
                       industry_slots={c["id"]:c["observed"] for c in calc["score_evidence"]["conditions"]
                                       if c["id"].startswith("relative_strength:industry_")})
            if row["r29_starter"]["decision"] in {"BUY", "BUY_SMALL"}:
                row["reference_plan"] = d["reference_plan"]
                row["fill_status"] = "NOT_OBSERVED_NO_ORDER_AUTHORITY"
    return row


def _chunk(pairs, directory):
    with ReportEvidenceReader(directory) as reader:
        return [compare(reader.resolve(ref), row) for ref,row in pairs]


def build(source, control_path, workers):
    bundle = json.loads(source.read_bytes())
    control = json.loads(control_path.read_bytes())
    refs = bind_refs(control, bundle)
    if not 1 <= workers <= 4 or not refs:
        raise ValueError("R29_UNIVERSE_OR_WORKERS_INVALID")
    pairs = [(refs[r["symbol"]], r) for r in control["rows"]]
    chunks = [pairs[i:i+12] for i in range(0,len(pairs),12)]
    work = partial(_chunk, directory=source.parent)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch in pool.map(work, chunks):
            rows.extend(batch)
            print(f"Validated {len(rows)}/{len(pairs)}", flush=True)
    return dict(schema="les-r29-paired-research/v1", source_bundle_id=digest(bundle),
                control_id=digest(control), technical_policy=rule_score_r29.score_policy(), starter_policy=starter.policy(),
                technical_policy_id=identity(rule_score_r29.score_policy()), starter_policy_id=identity(starter.policy()),
                retrospective_only=True, new_authorizations=False, population=len(rows),
                summary={arm:dict(decisions=dict(Counter(r[arm]["decision"] for r in rows)),
                                  final_zero=sum(r[arm]["score"]["final_score"] == 0 for r in rows),
                                  final_missing=sum(r[arm]["score"]["final_score"] is None for r in rows)) for arm in ARMS},
                rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("control", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, choices=range(1,5), default=1)
    args = p.parse_args()
    output = build(args.source, args.control, args.workers)
    write_once(args.output, output)
    print(json.dumps(output["summary"]), flush=True)


if __name__ == "__main__":
    main()
