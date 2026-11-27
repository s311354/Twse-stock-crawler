"""Offline, paired verified-starter study; never changes official R30, PAE or orders."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from copy import deepcopy
from functools import partial
import json
from math import isfinite
from pathlib import Path
import sqlite3
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from application.replay_contracts import digest
from domain.les_v7.contracts import identity
from domain.les_v7.policy_r30 import BASELINE_VERSION, starter_policy
from domain.les_v7.report import validate_report
from domain.les_v7.routing_r15 import _score
from domain.les_v7.rule_baseline import baseline_policy
from examples.research.audit_r27_profitability import audit_stock
from examples.audit_les_execution_gaps import table_quote, explain_quote
from infrastructure.research_archive import write_once
from infrastructure.storage.report_evidence import ReportEvidenceReader, SCHEMA


def policy():
    # Keep R30's 8% reference and 1.5/2.5 ATR curve. Replace the percent cliff
    # with a taper to zero at twice that reference. Both ends of the permissible
    # entry band must already pass native execution, including costs.
    return dict(version="R31_VERIFIED_STOP_TAPER_STUDY_1", source=BASELINE_VERSION,
        full_fraction=.08, zero_fraction=.16, full_atr=1.5, zero_atr=2.5,
        thresholds=[45., 40., 35., 30.], slot="execution:stop", maximum_points=4.,
        order_authority=False, sample="RETROSPECTIVE_NOT_OOS")


def tapered_stop(receipt, native_plan, rule):
    if not native_plan or receipt["state"] != "PASS" or receipt["liquidity"]["state"] != "PASS":
        return None
    branch = receipt["tactical"]
    if branch["state"] != "PASS" or any(branch[k]["state"] != "PASS" for k in ("band","close")):
        return None
    stop = native_plan["stop"]
    band = branch["band"]
    if any(type(v) not in (int,float) or not isfinite(v) or v <= 0 for v in (stop,band["entry"],band["stop_atr"])):
        return None
    entry = band["entry"]
    if stop >= entry or entry != band["executable_band"][1]:
        return None
    def taper(value, full, zero):
        return min(1., max(0., (zero-value)/(zero-full)))
    return min(taper((entry-stop)/entry,rule["full_fraction"],rule["zero_fraction"]),
               taper(band["stop_atr"],rule["full_atr"],rule["zero_atr"]))


def study(report):
    validate_report(report)
    d, env = report["diagnostics"],report["envelope"]
    old = d["rule_baseline"]
    if old["policy"] != baseline_policy(version=BASELINE_VERSION):
        raise ValueError("SELLOFF_STUDY_REQUIRES_NATIVE_R30")
    r, execution = d["r19_route_evaluation"], d["execution_assessment"]
    receipt = r["r30_starter"]
    decision, final = env["strategy"]["strategy_decision"], env["score"]["final_score"]
    errors = d["daily_input_errors"]
    eligible = receipt["eligible_before_score"] and not errors
    rule = policy()
    output = dict(r30=decision, r30_final=final, r31_final=final,
        pre_score_eligible=eligible, cap=receipt["total_cap"], old_stop_points=None, new_stop_points=None,
        scenarios={str(int(t)):decision for t in rule["thresholds"]})
    if not eligible:
        return output
    admission = d["entry_admission"]
    if not (receipt["policy_id"] == identity(starter_policy()) and 0 < receipt["total_cap"] <= 1
            and decision in {"BUY_SMALL","AVOID"} and r["source_state"] == "VERIFIED"
            and not r["source_unknowns"] and r["plan_state"] == "READY" and admission["state"] == "ALLOWED"
            and admission["tactical_small_allowed"] and r["execution_assessment_id"] == execution["assessment_id"]):
        raise ValueError("INVALID_NATIVE_STARTER_BINDING")
    ledger = deepcopy(old["score_evidence"])
    penalties = r["tactical"]["penalties"]
    if _score(ledger,penalties)["final_score"] != final:
        raise ValueError("NATIVE_TECHNICAL_SCORE_DID_NOT_REPRODUCE")
    slot, = [c for c in ledger["conditions"] if c["id"] == rule["slot"]]
    if not slot["observed"] or slot["weight"] != rule["maximum_points"]:
        raise ValueError("INVALID_STOP_SLOT")
    credit = tapered_stop(execution, d["reference_plan"],rule)
    if credit is None:
        raise ValueError("MISSING_VERIFIED_EXECUTION")
    before = slot["earned_points"]
    slot["fraction"] = max(slot["fraction"], credit)
    slot["earned_points"] = slot["fraction"] * slot["weight"]
    updated = _score(ledger,penalties)["final_score"]
    output.update(r31_final=updated, old_stop_points=before, new_stop_points=slot["earned_points"],
        scenarios={str(int(t)):"BUY_SMALL" if updated >= t else "AVOID" for t in rule["thresholds"]})
    return output


def check(report, ref, db, root, market_db):
    arms = study(report)
    d,env = report["diagnostics"],report["envelope"]
    route,execution = d["r19_route_evaluation"],d["execution_assessment"]
    row = dict(symbol=report["symbol"],signal_date=report["signal_date"],
        cutoff=env["event"]["cutoff_at"],report_sha256=ref["report_sha256"],daily_input_errors=d["daily_input_errors"],
        quality=d["quality"]["status"],r27=dict(decision=arms["r30"],unknowns=route["source_unknowns"]))
    financial = audit_stock(report,row,db,root,independent_fields=True)
    row.pop("r27")
    quotes = {}
    if "EXECUTION_EVIDENCE" in route["source_unknowns"] and d["features"].get("bid") is None:
        packet=d["native_evidence"]["source_packet"]
        for market_type in ("13","ALLBUT0999"):
            try:
                raw,src=table_quote(market_db,row["signal_date"],row["symbol"],row["cutoff"],market_type)
                quotes[market_type]=dict(source=src, result=explain_quote(raw,day=row["signal_date"],
                    market_bar=packet["market_rows"][-1],quote_bar=packet["quote_market_rows"][-1]))
            except ValueError as exc:
                quotes[market_type]=dict(unverified=str(exc))
    row.update(arms, execution_id=execution["assessment_id"], gate_states={g["gate_id"]:g["state"] for g in d["gate_receipts"]},
        setup=route["setup_state"],source_state=route["source_state"],source_unknowns=route["source_unknowns"],
        source_failures=route["source_failures"],plan_state=route["plan_state"], reasons=env["strategy"]["reason_codes"],
        plan=d["reference_plan"], tactical_execution=execution["tactical"], liquidity=execution["liquidity"],
        fields=financial["fields"],filing=financial["filing"],quality_details=financial["native_quality"],
        sector_evidence={k:v for k,v in d["rule_baseline"]["features"].items() if k.startswith("industry_")},
        quotes=quotes, account_id=report["pae_authorization"]["account_sha256"])
    return row


def chunk(refs, directory, mops, market):
    def readonly(path):
        return closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True))
    with ReportEvidenceReader(directory) as reader, readonly(mops) as db, readonly(market) as market_db:
        db.row_factory = market_db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        market_db.execute("BEGIN")
        return [check(reader.resolve(ref),ref,db,mops.parent,market_db) for ref in refs]


def main():
    p=ArgumentParser(description=__doc__)
    for k in ("manifest","mops","market","output"):
        p.add_argument(k,type=Path)
    p.add_argument("--manifest-id",required=True)
    p.add_argument("--store",type=Path,help="Directory of the report evidence DB; defaults to the manifest directory.")
    p.add_argument("--count",type=int,required=True)
    p.add_argument("--workers",type=int,choices=range(1,5),default=2)
    a=p.parse_args()
    b=json.loads(a.manifest.read_bytes())
    refs=b["reports"]+b.get("stale_reports",[])
    if (not refs or digest(b)!=a.manifest_id or b.get("storage_schema")!="daily-reports/v2"
            or any(r.get("schema")!=SCHEMA for r in refs) or len(refs)!=a.count or len({r["symbol"] for r in refs})!=a.count):
        raise ValueError("SOURCE_OR_UNIVERSE_MISMATCH")
    rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for block in pool.map(partial(chunk,directory=a.store or a.manifest.parent,mops=a.mops,market=a.market),
                              (refs[i:i+8] for i in range(0,len(refs),8))):
            rows.extend(block)
            print(f"Verified {len(rows)}/{len(refs)}",flush=True)
    summary={str(int(t)):dict(Counter(r["scenarios"][str(int(t))] for r in rows)) for t in policy()["thresholds"]}
    write_once(a.output,dict(schema="verified-selloff-study/v1", manifest_id=a.manifest_id, policy=policy(),
        policy_id=identity(policy()), retrospectively_selected=True, new_authorizations=False, fills_observed=False,
        population=len(rows), decisions=summary, rows=rows))
    print(summary)


if __name__=="__main__":
    main()
