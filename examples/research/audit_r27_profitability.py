"""Read-only residual Quality audit: immutable R26 report, R27 cohort and original MOPS filings.

Run with: python examples/research/audit_r27_profitability.py COMPARISON BUNDLE MOPS_DB OUTPUT
No network, recalculation of decisions, source-cache refresh or account access.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
from application.replay_contracts import aware_timestamp, digest
from domain.les_v7.quality_reported import validate_reported_result
from domain.strategies.low_entry_v6_filings import FIELD_CONCEPTS
from domain.strategies.low_entry_v6_quality_evidence import validated_proof_value
from infrastructure.fundamentals.ixbrl_parser import parse_ixbrl_evidence
from infrastructure.research_archive import write_once
from infrastructure.storage.report_evidence import ReportEvidenceReader, SCHEMA as REFERENCE_SCHEMA

FIELDS = ("revenue", "net_income", "basic_eps", "gross_margin", "operating_margin")
OPERANDS = ("revenue", "net_income", "basic_eps", "cost_of_revenue", "operating_income")
HEADER = ("symbol", "market", "source", "source_url", "content_sha256", "revision_id", "scope",
          "currency", "unit", "flow_basis", "period_end", "available_at")
NATIVE_CHECKS = {"availability", "currency_unit", "identity", "original_context", "period", "version"}


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def same(a, b):
    return number(a) and number(b) and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-10)


def field_result(value, unit, reasons=(), **extra):
    state = "MISSING" if not number(value) else "OBSERVED_NOT_VERIFIED" if reasons else "VERIFIED"
    return dict(status=state, observed_value=value if number(value) else None,
                verified_value=value if state == "VERIFIED" else None, unit=unit,
                reasons=list(reasons), **extra)


def original(db, root, source, symbol, period, cutoff):
    """Bind original to the *selected* filing revision. Never substitute a later filing."""
    available = source.get("available_at")
    if (not re.fullmatch(r"\d{4}Q[1-4]", period or "")
            or not re.fullmatch(r"[0-9a-f]{64}", source.get("content_sha256") or "")
            or source.get("symbol") != symbol or source.get("source") != "MOPS_IXBRL"
            or source.get("market") not in {"TWSE", "TPEX"} or not source.get("source_url")
            or source.get("revision_id") != source.get("content_sha256")
            or source.get("scope") not in {"consolidated", "individual"}
            or (source.get("currency"), source.get("unit")) != ("TWD", "thousand")
            or source.get("flow_basis") not in {"QUARTER", "YTD"}):
        return {}, (), ["FILING_IDENTITY_OR_BASIS_UNVERIFIED"]
    selected = db.execute("""SELECT symbol, fiscal_year, quarter, content_sha256, source_url,
        raw_path, statement_scope, available_at, fetched_at, availability_source, period_end, revision_number
        FROM filings WHERE symbol=? AND fiscal_year=? AND quarter=? AND content_sha256=?""",
        (symbol, int(period[:4]), int(period[-1]), source["content_sha256"])).fetchall()
    if len(selected) != 1:
        return {}, (), ["SOURCE_CATALOG_NOT_UNIQUE_OR_MISSING"]
    row = dict(selected[0])
    p = pd.Period(period, freq="Q")
    end = p.end_time.date().isoformat()
    start = p.start_time.date().isoformat() if source["flow_basis"] == "QUARTER" else f"{p.year}-01-01"
    meta = dict(row, start_date=start, end_date=end)
    if (row["statement_scope"] != source["scope"] or row["source_url"] != source["source_url"]
            or row["period_end"] != end or source["period_end"] != end
            or row["available_at"] != available):
        return meta, (), ["SOURCE_CATALOG_BINDING_MISMATCH"]
    try:
        if (aware_timestamp(available) > aware_timestamp(cutoff)
                or aware_timestamp(row["fetched_at"]) > aware_timestamp(cutoff)):
            return meta, (), ["SOURCE_NOT_OBSERVED_BY_CUTOFF"]
    except (AttributeError, TypeError, ValueError):
        return meta, (), ["SOURCE_TIME_UNVERIFIED"]
    path = (root / row["raw_path"]).resolve()
    if not path.is_relative_to((root / "raw").resolve()) or not path.is_file():
        return meta, (), ["ORIGINAL_FILE_MISSING_OR_OUTSIDE_RAW_STORE"]
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != row["content_sha256"]:
        return meta, (), ["ORIGINAL_FILE_HASH_MISMATCH"]
    facts, decoding = parse_ixbrl_evidence(content)
    return dict(meta, original_bytes=len(content), parser_version=decoding["parser_version"],
                original_hash_verified=True), facts, []


def operand(field, *, check, observed, period, header, meta, facts, source_errors):
    eps = field == "basic_eps"
    unit = "TWD/share" if eps else "TWD thousand"
    errors = list(source_errors)
    proof = check.get("evidence") or {}
    contexts = proof.get("contexts") or []
    if not check:
        errors.append("NATIVE_FIELD_CHECK_MISSING")
    elif not (check.get("field") == field and check.get("period") == period
              and check.get("status") == "VERIFIED_REPORTED" and check.get("evidence_level") == "CANONICAL_ORIGINAL"
              and check.get("basis") == header.get("flow_basis") and check.get("value_unit") == unit
              and all(check.get(k) == header.get(k) for k in
                      ("symbol", "market", "source", "source_url", "revision_id", "content_sha256",
                       "scope", "currency", "unit", "available_at"))
              and set(check.get("checks", {})) == NATIVE_CHECKS and all(v is True for v in check["checks"].values())
              and same(check.get("value"), observed)):
        errors.append("NATIVE_FIELD_RECEIPT_OR_VALUE_MISMATCH")
    if not source_errors:
        start, end = meta["start_date"], meta["end_date"]
        # Receipt projections omit the symbol; outer check, catalog, bytes and source URL bind it.
        origin = {k: v for k, v in header.items() if k != "symbol"}
        reparsed = validated_proof_value(proof, origin, field, start=start, end=end)
        if (not same(reparsed, observed) or proof.get("source_url") != header["source_url"]
                or proof.get("basis") != header["flow_basis"] or proof.get("inputs")):
            errors.append("NATIVE_ORIGINAL_CONTEXT_MISMATCH")
        raw = [f for f in facts if not f.dimensions and f.concept in FIELD_CONCEPTS[field]
               and f.start_date == start and f.end_date == end]
        raw_unit = "iso4217:TWD/xbrli:shares" if eps else "iso4217:TWD"
        facts_ok = all(f.unit == raw_unit and same(f.numeric_value, observed if eps else
                       observed * 1000 if number(observed) else None) for f in raw)
        def signature(concept, context_id, value, unit):
            return (concept, context_id, value, unit)
        raw_ids = {signature(f.concept, f.context_id, f.numeric_value, f.unit) for f in raw}
        check_ids = {signature(c.get("concept"), c.get("context_id"), c.get("numeric_value"), c.get("unit"))
                     for c in contexts if not c.get("dimensions") and c.get("start_date") == start
                     and c.get("end_date") == end}
        if not raw or not facts_ok or raw_ids != check_ids or not check_ids:
            errors.append("ORIGINAL_IXBRL_CONCEPT_CONTEXT_UNIT_OR_AMOUNT_MISMATCH")
    return field_result(observed, unit, errors, check_id=f"{period}:{field}" if period else None,
        native_verification=check.get("status"), contexts=contexts)


def margin(name, operands, native):
    sub = "cost_of_revenue" if name == "gross_margin" else "operating_income"
    revenue = operands["revenue"]["verified_value"]
    other = operands[sub]["verified_value"]
    errs = []
    if revenue is None or other is None:
        errs.append("SAME_FILING_VERIFIED_OPERANDS_REQUIRED")
    elif revenue <= 0:
        errs.append("REVENUE_NOT_POSITIVE")
    elif not same(native, (revenue - other if sub == "cost_of_revenue" else other) / revenue):
        errs.append("NATIVE_MARGIN_ARITHMETIC_MISMATCH")
    return field_result(native, "ratio", errs, operands=["revenue", sub], formula=(
        "(revenue - cost_of_revenue) / revenue" if name == "gross_margin" else "operating_income / revenue"))


def reconciled_margin(field, ops, native, *, independent_fields):
    if not independent_fields:
        return margin(field, ops, native)
    # Derive only from operands already verified on the same original, not
    # across filings. A conflicting *present* metric must never be replaced.
    revenue = ops["revenue"]["verified_value"]
    other = ops["cost_of_revenue" if field == "gross_margin" else "operating_income"]["verified_value"]
    value = native
    if native is None and revenue is not None and revenue > 0 and other is not None:
        value = (revenue - other if field == "gross_margin" else other) / revenue
    return dict(margin(field, ops, value), native_scored_metric_present=native is not None)


def audit_stock(report, cmp_row, db, root, *, independent_fields=False):
    q, symbol = report["diagnostics"]["quality"], report["symbol"]
    cutoff = report["envelope"]["event"]["cutoff_at"]
    if (cmp_row["symbol"] != symbol or cmp_row["report_sha256"] != digest(report)
            or cmp_row["signal_date"] != report["signal_date"] or cmp_row["quality"] != q["status"]
            or cmp_row["cutoff"] != cutoff or q.get("cutoff_at") != cutoff):
        raise ValueError("PROFIT_AUDIT_REPORT_COMPARISON_BINDING_MISMATCH")
    validate_reported_result(q)
    header = q.get("financial_safety_source") or {}
    period = q.get("latest_period")
    reported = q.get("reported_result") or {}
    metrics = reported.get("metrics") or {}
    current = (metrics.get("quality_reported_inputs") or {}).get("current") or {}
    meta, facts, errs = (original(db, root, header, symbol, period, cutoff) if header else
                         ({}, (), ["NO_ISSUER_BOUND_FINANCIAL_FILING"]))
    ops = {}
    for field in OPERANDS:
        check = q["field_checks"].get(f"{period}:{field}", {})
        observed = check.get("value") if field == "basic_eps" else current.get(field)
        # Some hard-rejected issuers never get numerical Quality metrics. Their
        # original may still report a verifiable loss. Never override a conflict.
        if independent_fields and observed is None:
            observed = check.get("value")
        ops[field] = operand(field, check=check, observed=observed, period=period,
                             header=header, meta=meta, facts=facts, source_errors=errs)
    fields = {f:(reconciled_margin(f, ops, metrics.get(f), independent_fields=independent_fields)
                 if f.endswith("margin") else ops[f]) for f in FIELDS}
    safety = q["financial_safety"]
    audit = (header.get("audit_evidence_r7") or {})
    return dict(symbol=symbol, signal_date=report["signal_date"], cutoff=cutoff,
        report_sha256=cmp_row["report_sha256"], r27_decision=cmp_row["r27"]["decision"],
        route_unknowns=cmp_row["r27"]["unknowns"], daily_input_errors=cmp_row["daily_input_errors"],
        native_quality=dict(status=q["status"], reason_codes=q["reason_codes"], warnings=q["warnings"],
            score=q.get("quality_score"), native_required_missing=metrics.get("quality_required_missing"),
            financial_safety=safety["state"], financial_safety_reasons=safety["reasons"],
            audit_proof_status=audit.get("status"), audit_proof_reason=audit.get("reason"),
            audit_classification=(safety.get("audit_classification") or {}).get("accounting_concern_classification")),
        filing=dict(period=period, **{k:header.get(k) for k in HEADER}, catalog=meta, source_errors=errs),
        fields=fields, margin_operands={k:ops[k] for k in ("cost_of_revenue", "operating_income")})


def build(comparison, bundle, mops_db):
    comp = json.loads(comparison.read_bytes())
    source = json.loads(bundle.read_bytes())
    refs = source["reports"] + source.get("stale_reports", [])
    indexed = {r["symbol"]: r for r in refs}
    rows = comp["rows"]
    if (comp.get("schema") != "les-r26-r27-fixed-report-review/v1" or digest(source) != comp["source_bundle_id"]
            or len(indexed) != len(refs) or len({r["symbol"] for r in rows}) != len(rows)
            or set(indexed) != {r["symbol"] for r in rows} or len(rows) != comp["total"]):
        raise ValueError("PROFIT_AUDIT_COHORT_BINDING_MISMATCH")
    results = []
    db = sqlite3.connect(mops_db.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        db.row_factory = sqlite3.Row
        with ReportEvidenceReader(bundle.parent) as reader:
            for row in rows:
                if row["r27"]["decision"] != "DATA_INSUFFICIENT":
                    continue
                ref = indexed[row["symbol"]]
                if ref.get("schema") != REFERENCE_SCHEMA or row["report_sha256"] != ref["report_sha256"]:
                    raise ValueError("PROFIT_AUDIT_IMMUTABLE_REFERENCE_REQUIRED")
                results.append(audit_stock(reader.resolve(ref), row, db, mops_db.parent))
    finally:
        db.close()
    return dict(schema="r27-residual-profitability-and-native-quality/v1",
        comparison_sha256=digest(comp), source_bundle_sha256=digest(source),
        population=len(rows), residual_count=len(results), selection="r27.decision == DATA_INSUFFICIENT",
        source_recollected=False, report_or_gate_changed=False,
        summary=dict(quality=dict(Counter(r["native_quality"]["status"] for r in results)),
            by_field={f:dict(Counter(r["fields"][f]["status"] for r in results)) for f in FIELDS},
            native_reason_counts=dict(Counter(c for r in results for c in r["native_quality"]["reason_codes"]))),
        rows=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("comparison", "bundle", "mops_db", "output"):
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    result = build(a.comparison, a.bundle, a.mops_db)
    write_once(a.output, result)
    print(json.dumps(result["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
