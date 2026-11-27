"""Additive R28 cash-source diagnostic. No Quality, score or order authority.

Only the 2026-03-31 CI **individual** entry point is reviewed here. Its
official XSD imports SCF/CI. This is not an alias for a consolidated filing,
nor a registration of its other statements under any older Quality policy.
"""
from __future__ import annotations

from datetime import date
from math import isfinite
import re

from domain.financial_taxonomy import CASH_RECONCILING_COMPONENTS, TAXONOMY_PROFILES
from domain.les_v7.contracts import identity, timestamp
from domain.les_v7.rule_score_r28 import BASELINE_VERSION as BASELINE


DIAGNOSTIC = "individual_cash_reconciliation_r28"
SCHEMA_REF = "tifrs-ci-ir-2026-03-31.xsd"
ARCHIVE_SHA256 = "4e44e67647b1a5a575d416ef44614d9c5651bb0d895621e12f6b6ca64a457869"
IR_ENTRY_SHA256 = "22452aa2290cc688710d95b1501c91f75616b22347bb1a10f7e99a55242c829d"
_FLOW = ("cfo", "investing_cash_flow", "financing_cash_flow", "cash_fx_effect", "cash_change")
_INSTANT = ("cash_beginning", "cash_ending", "cash", *CASH_RECONCILING_COMPONENTS)
_FIELDS = (*_FLOW, *_INSTANT)
# The IR entry imports the same SCF/CI module, but only this bounded set of
# cash concepts is reviewed. No cost, debt, profitability or audit mapping.
_shared = TAXONOMY_PROFILES["tifrs-ci-cr-2026-03-31.xsd"]
_CONCEPTS = {k: _shared[k][0] for k in _FIELDS if k not in {"cfo", "cash"}}
_CONCEPTS.update(cfo="ifrs-full:CashFlowsFromUsedInOperatingActivities",
                 cash="ifrs-full:CashAndCashEquivalents")
_BIND = ("symbol", "market", "source", "source_url", "content_sha256", "revision_id",
         "available_at", "period_end", "scope", "currency", "unit", "flow_basis")


def cash_source(filing, *, symbol, market):
    """Called only after the repository checks the original bytes against its filing hash."""
    if filing.statement_scope != "individual" or tuple(filing.taxonomy_schema_refs) != (SCHEMA_REF,):
        return None
    end = filing.period_end
    if (not end or filing.quarter not in (1, 2, 3, 4) or
            end != f"{filing.fiscal_year}-{('03-31','06-30','09-30','12-31')[filing.quarter-1]}"):
        return None
    start = f"{filing.fiscal_year}-01-01"
    contexts = {k: [] for k in _FIELDS}
    by_concept = {v: k for k, v in _CONCEPTS.items()}
    for f in filing.facts:
        field = by_concept.get(f.concept)
        if not field or f.dimensions:
            continue
        if ((field in _FLOW and (f.start_date, f.end_date, f.instant) != (start, end, None))
                or (field in _INSTANT and (f.start_date, f.end_date, f.instant) != (None, None, end))):
            continue
        contexts[field].append(dict(concept=f.concept, context_id=f.context_id, unit=f.unit,
            start_date=f.start_date, end_date=f.end_date, instant=f.instant, dimensions=[],
            numeric_value=f.numeric_value if f.numeric_value is not None and isfinite(f.numeric_value) else None))
    return dict(schema="mops-individual-cash-source/r28-v1", schema_refs=[SCHEMA_REF],
        symbol=str(symbol), market=market, source="MOPS_IXBRL", source_url=filing.source_url,
        content_sha256=filing.content_sha256, revision_id=filing.content_sha256, revision_number=filing.revision_number,
        available_at=filing.available_at, period_end=end, scope="individual", currency="TWD",
        unit="thousand", flow_basis="YTD", contexts=contexts)


def cash_diagnostic(packet, quality, *, cutoff):
    """Rebuild a detached informational receipt; contradictory or absent FX is never zero."""
    source = quality.get("financial_safety_source") or {}
    if (packet.get("schema") != "mops-individual-cash-source/r28-v1" or packet.get("schema_refs") != [SCHEMA_REF]
            or packet.get("scope") != "individual" or packet.get("source") != "MOPS_IXBRL"
            or packet.get("flow_basis") != "YTD" or (packet.get("currency"), packet.get("unit")) != ("TWD", "thousand")
            or not re.fullmatch("[0-9a-f]{64}", packet.get("content_sha256") or "")
            or packet["content_sha256"] != packet.get("revision_id")
            or type(packet.get("revision_number")) is not int
            or packet.get("revision_number") != source.get("field_evidence", {}).get("cash", {}).get("revision_number")
            or timestamp(packet["available_at"]) > timestamp(cutoff)
            or timestamp(quality["cutoff_at"]) != timestamp(cutoff)
            or any(packet.get(k) != source.get(k) for k in _BIND)):
        raise ValueError("R28_INDIVIDUAL_CASH_ORIGINAL_BINDING_INVALID")
    end = date.fromisoformat(packet["period_end"])
    if (end.strftime("%m-%d") not in {"03-31", "06-30", "09-30", "12-31"}
            or set(packet["contexts"]) != set(_FIELDS)):
        raise ValueError("R28_INDIVIDUAL_CASH_PERIOD_OR_FIELDS_INVALID")
    start, end = f"{end.year}-01-01", end.isoformat()
    amounts, field_states = {}, {}
    for field, nodes in packet["contexts"].items():
        if not isinstance(nodes, list):
            raise ValueError("R28_INDIVIDUAL_CASH_CONTEXTS_INVALID")
        for n in nodes:
            if (n.get("concept") != _CONCEPTS[field] or not n.get("context_id") or n.get("dimensions") != []
                    or (n.get("start_date"), n.get("end_date"), n.get("instant")) !=
                       ((start, end, None) if field in _FLOW else (None, None, end))):
                raise ValueError("R28_INDIVIDUAL_CASH_CONTEXT_BINDING_INVALID")
        ok = all(n.get("unit") == "iso4217:TWD" and type(n.get("numeric_value")) in (int, float)
                 and isfinite(n["numeric_value"]) for n in nodes)
        values = {n["numeric_value"] / 1000 for n in nodes} if ok else set()
        amount = next(iter(values)) if len(values) == 1 else None
        amounts[field] = amount
        field_states[field] = ("NOT_REPORTED" if not nodes else "VERIFIED_REPORTED" if amount is not None
                               else "CONFLICT_OR_UNVERIFIED")
        if field in ("cfo", "cash") and source.get(field) is not None and amount != source[field]:
            amounts[field], field_states[field] = None, "NATIVE_ORIGINAL_FIELD_CONFLICT"
    components = [k for k in CASH_RECONCILING_COMPONENTS if packet["contexts"][k]]
    def check(left, right):
        operands = (*left, *right)
        missing = [k for k in operands if amounts[k] is None]
        delta = None if missing else sum(amounts[k] for k in right) - sum(amounts[k] for k in left)
        tolerance = len(operands) * .5  # same per-operand rounding allowance as native cash controls
        return dict(state="UNKNOWN" if missing else "PASS" if abs(delta) <= tolerance else "FAIL",
                    left=list(left), right=list(right), missing=missing, variance=delta, tolerance=tolerance)
    checks = dict(CASH_ACTIVITY_BRIDGE=check(_FLOW[:-1], ("cash_change",)),
        CASH_ROLL_FORWARD=check(("cash_beginning", "cash_change"), ("cash_ending",)),
        CASH_BALANCE_TIE=check(("cash", *components), ("cash_ending",)))
    receipt = dict(schema="individual-cash-same-original/r28-v1", cutoff_at=timestamp(cutoff).isoformat(),
        taxonomy_archive_sha256=ARCHIVE_SHA256, entry_xsd_sha256=IR_ENTRY_SHA256,
        source=packet, source_sha256=identity(packet), amounts=amounts, field_states=field_states, checks=checks,
        native_cash_checks={c["check_id"]: c["status"] for c in quality["financial_safety"].get("cash_checks", ())},
        native_quality_status=quality["status"], native_quality_reasons=list(quality["reason_codes"]),
        replaces_native_quality=False, entry_authority=False)
    return dict(receipt, receipt_sha256=identity(receipt))


def select_daily_cash_diagnostic(packets, quality, *, cutoff):
    """Optional YTD note only for a native current-original cash binding.

    Missing cash proof, annual-only or non-TWD sources remain the native
    Quality result. A present but inconsistent packet still fails validation.
    """
    source = quality.get("financial_safety_source") or {}
    if ((source.get("scope"), source.get("flow_basis"), source.get("currency"), source.get("unit"))
            != ("individual", "YTD", "TWD", "thousand")
            or type(source.get("field_evidence", {}).get("cash", {}).get("revision_number")) is not int):
        return None
    packet = packets.get(source.get("content_sha256"))
    return None if packet is None else cash_diagnostic(packet, quality, cutoff=cutoff)


def validate_diagnostic(report):
    diag = report["diagnostics"]
    receipt = diag[DIAGNOSTIC]
    from domain.les_v7.policy_r29 import BASELINE_VERSION as R29
    from domain.les_v7.policy_r30 import BASELINE_VERSION as R30
    from domain.les_v7.policy_r31 import BASELINE_VERSION as R31
    if ((diag.get("rule_baseline") or {}).get("policy", {}).get("policy_version") not in {BASELINE, R29, R30, R31}
            or identity(cash_diagnostic(receipt["source"], diag["quality"], cutoff=report["envelope"]["event"]["cutoff_at"])) != identity(receipt)):
        raise ValueError("R28_INDIVIDUAL_CASH_DIAGNOSTIC_INVALID")
