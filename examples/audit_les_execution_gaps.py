"""Explain R27 DATA_INSUFFICIENT execution gaps from retained TWSE quote rows.

Offline research only. Cache timestamps describe local observations, not an
exchange signature. Never substitutes a close, ask, or prior bid for the spread.
"""
import argparse
from contextlib import closing
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from application.replay_contracts import digest
from domain.les_v7.contracts import timestamp
from domain.les_v7.report import validate_report
from infrastructure.research_archive import write_once
from infrastructure.storage.report_evidence import ReportEvidenceReader


# MI_INDEX 16-column stock table, in the original TWSE order (not daily OHLC).
FIELDS = {"Volume": 2, "Trades": 3, "Amount": 4, "Open": 5, "High": 6,
          "Low": 7, "Close": 8, "Ask": 13}


def table_quote(db, day, symbol, cutoff, market_type):
    items = db.execute("""SELECT payload_json, cached_at_epoch FROM market_history_cache
        WHERE trade_date=? AND dataset='STOCK_TABLE' AND schema_version=1 AND market_type=?""",
        (day.replace("-", ""), market_type)).fetchall()
    if len(items) != 1:
        raise ValueError("EXECUTION_AUDIT_MISSING_OR_DUPLICATE_TABLE")
    payload, epoch = items[0]
    observed = datetime.fromtimestamp(epoch, timezone.utc)
    if observed > timestamp(cutoff):
        raise ValueError("EXECUTION_AUDIT_QUOTE_AFTER_CUTOFF")
    selected = [row for row in json.loads(payload) if row and row[0] == symbol]
    if len(selected) != 1 or len(selected[0]) != 16:
        raise ValueError("EXECUTION_AUDIT_MISSING_DUPLICATE_OR_MALFORMED_ROW")
    return selected[0], dict(market_type=market_type, cached_at=observed.isoformat(),
        payload_sha256=hashlib.sha256(payload.encode()).hexdigest(), raw_row_sha256=digest(selected[0]))


def retained_quote(db, day, symbol, cutoff):
    """Require unique, identical ELEC and whole-market rows known by cutoff."""
    quotes, observations = zip(*(table_quote(db, day, symbol, cutoff, market_type)
                                 for market_type in ("13", "ALLBUT0999")))
    if quotes[0] != quotes[1]:
        raise ValueError("EXECUTION_AUDIT_SOURCE_CONFLICT")
    return quotes[0], list(observations)


def explain_quote(raw, *, day, market_bar, quote_bar):
    """Corroborate the retained quote against both frozen lanes before labeling it."""
    def number(v):
        return Decimal(str(v).replace(",", ""))
    for bar in (market_bar, quote_bar):
        if (bar["Date"] != day or bar["Bid"] is not None
                or any(number(raw[i]) != number(bar[name]) for name, i in FIELDS.items())):
            raise ValueError("EXECUTION_AUDIT_FROZEN_ROW_MISMATCH")
    if raw[11] not in ("--", "", None):
        raise ValueError("EXECUTION_AUDIT_RAW_BID_NOT_MISSING")
    confirmed = (raw[11] == "--" and raw[12] == "0" and number(raw[13]) > 0
        and raw[14] not in ("--", "", None) and number(raw[14]) > 0)
    return dict(reason="ONE_SIDED_FINAL_QUOTE_NO_DISPLAYED_BID" if confirmed
            else "MISSING_BID_CAUSE_NOT_CONFIRMED",
        raw_bid=raw[11], raw_bid_size=raw[12], raw_ask=raw[13], raw_ask_size=raw[14],
        close=market_bar["Close"], high=market_bar["High"], low=market_bar["Low"],
        close_equals_low_and_ask=market_bar["Close"] == market_bar["Low"] == market_bar["Ask"],
        price_limit_status="NOT_CERTIFIED_BY_QUOTE_ROWS")


def audit(bundle_path, comparison_path, cache_path):
    bundle, comparison = (json.loads(p.read_bytes()) for p in (bundle_path, comparison_path))
    if (comparison["schema"] != "les-r26-r27-fixed-report-review/v1"
            or comparison["source_bundle_id"] != digest(bundle)):
        raise ValueError("EXECUTION_AUDIT_COMPARISON_SOURCE_MISMATCH")
    refs = bundle["reports"] + bundle.get("stale_reports", [])
    indexed = {ref["symbol"]: ref for ref in refs}
    rows = comparison["rows"]
    if (len(indexed) != len(refs) or len(rows) != len(refs)
            or {r["symbol"] for r in rows} != indexed.keys()):
        raise ValueError("EXECUTION_AUDIT_UNIVERSE_MISMATCH")
    selected = [r for r in rows if r["r27"]["decision"] == "DATA_INSUFFICIENT"
                and "EXECUTION_EVIDENCE" in r["r27"]["unknowns"]]
    results = []
    with ReportEvidenceReader(bundle_path.parent) as reader, closing(sqlite3.connect(
            cache_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for row in selected:
            symbol, day, cutoff = row["symbol"], row["signal_date"], row["cutoff"]
            ref = indexed[symbol]
            report = reader.resolve(ref)
            validate_report(report)
            d = report["diagnostics"]
            packet = d["native_evidence"]["source_packet"]
            if (row["report_sha256"] != ref["report_sha256"] or report["signal_date"] != day
                    or timestamp(report["envelope"]["event"]["cutoff_at"]) != timestamp(cutoff)
                    or packet["market"] != "TWSE" or packet["symbol"] != symbol):
                raise ValueError("EXECUTION_AUDIT_REPORT_BINDING_MISMATCH")
            raw, sources = retained_quote(db, day, symbol, cutoff)
            quote = explain_quote(raw, day=day, market_bar=packet["market_rows"][-1],
                quote_bar=packet["quote_market_rows"][-1])
            execution = d["execution_assessment"]
            if (execution["tactical"]["state"] != "UNKNOWN" or execution["liquidity"]["spread"] is not None
                    or d["features"]["bid"] is not None or d["features"]["spread"] is not None):
                raise ValueError("EXECUTION_AUDIT_NOT_A_FROZEN_MISSING_BID_CASE")
            results.append(dict(symbol=symbol, signal_date=day, cutoff=cutoff,
                report_sha256=row["report_sha256"], assessment_id=execution["assessment_id"],
                source_available_at=packet["market_evidence"]["source_available_at"],
                raw_sources=sources, quote=quote, liquidity=execution["liquidity"],
                core=execution["core"]["state"], tactical=execution["tactical"]["state"],
                tactical_close=execution["tactical"]["close"]["state"],
                tactical_band=execution["tactical"]["band"]["state"], r27_unknowns=row["r27"]["unknowns"]))
    return dict(schema="les-execution-missing-bid-audit/v1", source_bundle_id=digest(bundle),
        comparison_id=digest(comparison), scope="R27_DATA_INSUFFICIENT_WITH_EXECUTION_EVIDENCE",
        raw_basis="LOCAL_CACHED_TWSE_TABLES_NOT_SIGNED_TRANSPORT", rows=results,
        policy_changed=False, source_recollected=False, new_authorizations=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "comparison", "market_cache", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = audit(args.bundle, args.comparison, args.market_cache)
    write_once(args.output, result)
    print(f"Verified {len(result['rows'])} frozen execution gaps: {args.output}")


if __name__ == "__main__":
    main()
