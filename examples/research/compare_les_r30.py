"""Paired offline test on a retained R29 universe. No live data, account updates or orders."""
from argparse import ArgumentParser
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
from domain.les_v7 import policy_r29, rule_score_r29, rule_score_r30
from domain.les_v7.contracts import identity
from domain.les_v7.report import validate_report
from domain.les_v7.routing_r19 import score_routes
from domain.les_v7.rule_baseline import CONFIG, baseline_policy
from examples.research.compare_les_r29 import archived_route_inputs
from infrastructure.research_archive import write_once
from infrastructure.storage.report_evidence import ReportEvidenceReader


def compare(report, ref):
    validate_report(report)
    d, env = report["diagnostics"], report["envelope"]
    old = d["rule_baseline"]
    policy = baseline_policy(old["policy"]["market"], version=policy_r29.BASELINE_VERSION)
    if (old["policy"] != policy or old["policy_id"] != identity(policy)
            or any(report[k] != ref[k] for k in ("symbol", "signal_date", "parameter_version"))):
        raise ValueError("R30_CONTROL_BINDING_MISMATCH")
    prepared, args = archived_route_inputs(report, policy)
    execution, errors = d["execution_assessment"], d["daily_input_errors"]
    authorization = report.get("pae_authorization") or {}
    row = dict(symbol=ref["symbol"], signal_date=ref["signal_date"], cutoff=env["event"]["cutoff_at"],
               report_sha256=ref["report_sha256"], account_sha256=authorization.get("account_sha256"),
               quality=d["quality"]["status"], quality_score=d["quality"]["quality_score"],
               gate_states={r.gate_id:r.state for r in args["gates"]}, errors=errors,
               liquidity=execution["liquidity"]["state"], execution_id=execution["assessment_id"],
               setup=args["selection"].context, drawdown60=args["features"].get("drawdown60"))
    for arm, module, scorer in (("r29", rule_score_r29, rule_score_r29.score_factors_r29),
                                ("r30", rule_score_r30, rule_score_r30.score_factors_r30)):
        scored = scorer(args["features"], args["selection"], args["plan"], args["native_features"],
                        config=CONFIG, policy=module.score_policy())
        calc = score_routes(prepared, scored=scored, **args)
        score, signal = daily_input_outcome(calc["score"], calc["decision"], errors=errors)
        route = calc["r19_route_evaluation"]
        row[arm] = dict(score=score, decision=signal, ledger_id=identity(calc["score_evidence"]),
                        eligible_before_score=not errors and route["r29_starter"]["eligible_before_score"],
                        cap=route["r29_starter"]["total_cap"])
        if arm == "r29":
            checks = dict(ledger=identity(old["score_evidence"]) == row[arm]["ledger_id"],
                score=all(env["score"][k] == v for k,v in score.items()),
                signal=signal == env["strategy"]["strategy_decision"],
                routing=route == d["r19_route_evaluation"], admission=calc["entry_admission"] == d["entry_admission"],
                factor_values=identity(calc["factors"]) == identity(env["score"]["factor_values"]),
                weights=identity(calc["weights"]) == identity(env["score"]["applicable_weights"]))
            if not all(checks.values()):
                raise ValueError(f"R30_CONTROL_DID_NOT_REPRODUCE:{ref['symbol']}:{checks}")
            row.update(source_state=route["source_state"], source_unknowns=route["source_unknowns"],
                       plan_state=route["plan_state"], vetoes=calc["technical_vetoes"],
                       admission=calc["entry_admission"]["state"], risk_reasons=args["risks"])
        if signal in {"BUY", "BUY_SMALL"}:
            row["reference_plan"] = d["reference_plan"]
            row["original_indicative_shares"] = authorization.get("indicative_shares")
    return row


def _chunk(refs, directory):
    with ReportEvidenceReader(directory) as reader:
        return [compare(reader.resolve(ref), ref) for ref in refs]


def build(source, workers, expected_count, expected_id):
    bundle = json.loads(source.read_bytes())
    if bundle.get("storage_schema") != "daily-reports/v2" or digest(bundle) != expected_id:
        raise ValueError("R30_MANIFEST_MISMATCH")
    refs = bundle["reports"] + bundle.get("stale_reports", [])
    if not refs or len(refs) != expected_count or len({r["symbol"] for r in refs}) != len(refs):
        raise ValueError("R30_INCOMPLETE_OR_DUPLICATE_UNIVERSE")
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch in pool.map(partial(_chunk, directory=source.parent),
                              [refs[i:i+12] for i in range(0,len(refs),12)]):
            rows.extend(batch)
            print(f"Verified {len(rows)}/{len(refs)}", flush=True)
    return dict(schema="les-r30-paired-research/v1", source_bundle_id=expected_id, population=len(rows),
                policy_ids={k:identity(p) for k,p in (("routing",baseline_policy(version=policy_r29.BASELINE_VERSION)),
                    ("r29",rule_score_r29.score_policy()),("r30",rule_score_r30.score_policy()))},
                retrospective_only=True, new_authorizations=False, fills_observed=False,
                decisions={k:dict(Counter(r[k]["decision"] for r in rows)) for k in ("r29","r30")},
                rows=rows)


def main():
    parser = ArgumentParser(description=__doc__)
    for k in ("source", "output"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--manifest-id", required=True)
    parser.add_argument("--expected-count", required=True, type=int)
    parser.add_argument("--workers", type=int, choices=range(1,5), default=1)
    args = parser.parse_args()
    result = build(args.source, args.workers, args.expected_count, args.manifest_id)
    write_once(args.output, result)
    print(result["decisions"])


if __name__ == "__main__":
    main()
