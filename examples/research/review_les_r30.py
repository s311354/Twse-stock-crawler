"""Join completed offline audits, explain missing quotes, optionally compare starter thresholds."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from application.replay_contracts import digest
from examples.audit_les_execution_gaps import explain_quote, table_quote
from examples.research.audit_r29_open import observe
from infrastructure.research_archive import write_once
from infrastructure.storage.report_evidence import ReportEvidenceReader


def eligible(row):
    study = row["r30"]
    return (study["eligible_before_score"] and study["cap"] is not None and study["cap"] > 0
            and not row["errors"] and not row["source_unknowns"] and not row["vetoes"]
            and row["source_state"] == "VERIFIED" and row["plan_state"] == "READY"
            and row["admission"] == "ALLOWED" and row["liquidity"] == "PASS"
            and study["decision"] in {"BUY_SMALL", "AVOID"} and study["score"]["final_score"] is not None)


def threshold_scenarios(rows):
    # Only the verified R29 starter minimum changes. No new allocation or account claims.
    return [dict(minimum=t, core=[r["symbol"] for r in rows if r["r30"]["decision"] == "BUY"],
        small=[r["symbol"] for r in rows if (eligible(r) and r["r30"]["score"]["final_score"] >= t)
               or (not eligible(r) and r["r30"]["decision"] == "BUY_SMALL")]) for t in (55, 50, 45)]


def review(bundle, paired, financial, db, reader, *, sensitivity=False):
    refs = bundle["reports"] + bundle.get("stale_reports", [])
    idx = {r["symbol"]:r for r in refs}
    if (paired.get("schema") != "les-r30-paired-research/v1"
            or financial.get("schema") != "native-r29-profitability-execution/v2"
            or financial.get("selection") != "ALL_ARCHIVED_SYMBOLS"
            or len(idx) != len(refs) or not refs):
        raise ValueError("R30_REVIEW_COMPLETE_PAIRED_AUDITS_REQUIRED")
    for doc in (paired, financial):
        if (doc["source_bundle_id"] != digest(bundle) or doc["population"] != len(idx)
                or len(doc["rows"]) != len(idx) or {r["symbol"] for r in doc["rows"]} != idx.keys()
                or any(r["report_sha256"] != idx[r["symbol"]]["report_sha256"] for r in doc["rows"])):
            raise ValueError("R30_REVIEW_SOURCE_OR_POPULATION_MISMATCH")
    rows, gaps, opens = paired["rows"], [], []
    for r in rows:
        if r["r30"]["decision"] in {"BUY", "BUY_SMALL"}:
            opens.append(observe(db, r))
        if r["r29"]["decision"] != "DATA_INSUFFICIENT" or "EXECUTION_EVIDENCE" not in r["source_unknowns"]:
            continue
        report = reader.resolve(idx[r["symbol"]])
        packet = report["diagnostics"]["native_evidence"]["source_packet"]
        if (packet["market"] != "TWSE" or packet["symbol"] != r["symbol"] or r["cutoff"] != report["envelope"]["event"]["cutoff_at"]
                or r["signal_date"] != report["signal_date"]):
            raise ValueError("R30_QUOTE_BINDING_MISMATCH")
        gap = dict(symbol=r["symbol"], cutoff=r["cutoff"], report_sha256=r["report_sha256"], sources={}, quotes={})
        for market in ("13", "ALLBUT0999"):
            try:
                raw, src = table_quote(db, r["signal_date"], r["symbol"], r["cutoff"], market)
                gap["sources"][market] = src
                gap["quotes"][market] = explain_quote(raw, day=r["signal_date"],
                    market_bar=packet["market_rows"][-1], quote_bar=packet["quote_market_rows"][-1])
            except ValueError as exc:
                gap["quotes"][market] = dict(reason=str(exc))
        gaps.append(gap)
    return dict(schema="les-r30-execution-review/v1", source_bundle_id=digest(bundle),
        comparison_id=digest(paired), field_audit_id=digest(financial), retrospective_only=True, new_authorizations=False,
        technical_score_changes=sum(r["r29"]["score"]["raw_score"] != r["r30"]["score"]["raw_score"] for r in rows),
        residual_unknowns={r["symbol"]:r["source_unknowns"] for r in rows if r["r30"]["decision"] == "DATA_INSUFFICIENT"},
        plan_counts=dict(Counter(r["plan_state"] for r in rows)), eligible_starters=sum(eligible(r) for r in rows),
        sensitivity=threshold_scenarios(rows) if sensitivity else None, retained_quote_diagnostics=gaps,
        postdecision_open_observations=opens)


def main():
    p = ArgumentParser(description=__doc__)
    for k in ("manifest","paired","field_audit","market_db","output"):
        p.add_argument(k, type=Path)
    p.add_argument("--sensitivity", action="store_true", help="Offline 55/50/45 grid only; never activates a policy")
    a = p.parse_args()
    with closing(sqlite3.connect(a.market_db.resolve().as_uri()+"?mode=ro",uri=True)) as db, ReportEvidenceReader(a.manifest.parent) as reader:
        db.execute("BEGIN")
        result = review(*(json.loads(f.read_bytes()) for f in (a.manifest, a.paired, a.field_audit)),
                        db, reader, sensitivity=a.sensitivity)
    write_once(a.output, result)
    print(result["eligible_starters"], result["sensitivity"])


if __name__ == "__main__":
    main()
