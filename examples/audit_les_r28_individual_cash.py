"""Independently replay R28's supplemental cash checks from hashed local originals, without activation."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from domain.fundamental_derivation import FiledFact, FiledFinancials
from domain.les_v7.contracts import identity
from domain.les_v7.individual_cash_r28 import cash_diagnostic, cash_source
from domain.les_v7.quality_reported import validate_reported_result
from infrastructure.fundamentals.ixbrl_parser import ixbrl_schema_refs, parse_ixbrl
from infrastructure.research_archive import write_once
from infrastructure.storage.report_evidence import ReportEvidenceReader


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=Path)
    p.add_argument("mops_root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--symbols", nargs="+", required=True)
    args = p.parse_args()
    bundle = json.loads(args.index.read_bytes())
    refs = [r for r in bundle["reports"] if r["symbol"] in args.symbols]
    if sorted(r["symbol"] for r in refs) != sorted(args.symbols):
        raise ValueError("MISSING_OR_DUPLICATE_SELECTED_REPORT")
    db = (args.mops_root / "mops.sqlite3").resolve().as_uri() + "?mode=ro"
    raw_root = (args.mops_root / "raw").resolve()
    results = []
    with sqlite3.connect(db, uri=True) as con, ReportEvidenceReader(args.index.parent) as reader:
        con.row_factory = sqlite3.Row
        for ref in refs:
            report = reader.resolve(ref)
            quality = report["diagnostics"]["quality"]
            validate_reported_result(quality)  # native arithmetic, field/period and original safety reconstruction
            src = quality["financial_safety_source"]
            rows = con.execute("""SELECT fiscal_year,quarter,available_at,revision_number,content_sha256,
                source_url,period_end,statement_scope,raw_path FROM filings WHERE symbol=? AND content_sha256=?""",
                (report["symbol"], src["content_sha256"])).fetchall()
            if len(rows) != 1:
                raise ValueError("UNIQUE_BOUND_LOCAL_ORIGINAL_REQUIRED")
            args0 = dict(rows[0])
            path = (args.mops_root / args0.pop("raw_path")).resolve()
            if not path.is_relative_to(raw_root):
                raise ValueError("INVALID_ORIGINAL_PATH")
            raw = path.read_bytes()
            if sha256(raw).hexdigest() != src["content_sha256"]:
                raise ValueError("FILING_ORIGINAL_HASH_MISMATCH")
            filing = FiledFinancials(**args0, facts=tuple(FiledFact(**asdict(f)) for f in parse_ixbrl(raw)),
                                     taxonomy_schema_refs=ixbrl_schema_refs(raw))
            packet = cash_source(filing, symbol=report["symbol"], market=src["market"])
            if packet is None:
                raise ValueError("SOURCE_OUTSIDE_REVIEWED_IR_PROFILE")
            receipt = cash_diagnostic(packet, quality, cutoff=report["envelope"]["event"]["cutoff_at"])
            results.append(dict(symbol=report["symbol"], report_sha256=ref["report_sha256"], diagnostic=receipt))
            print(report["symbol"], {k: v["state"] for k,v in receipt["checks"].items()}, quality["status"], flush=True)
    write_once(args.output, dict(schema="fixed-source-r28-individual-cash-review/v1",
        source_index_sha256=identity(bundle), policy_counterfactual=True,
        new_source_observations=False, new_authorizations=False, rows=results))


if __name__ == "__main__":
    main()
