"""Synthetic individual-filing packets, never used as historical evidence."""
from copy import deepcopy
from dataclasses import replace

import pytest

from domain.fundamental_derivation import FiledFact, FiledFinancials
from domain.les_v7.contracts import identity
from domain.les_v7.individual_cash_r28 import (
    BASELINE, DIAGNOSTIC, SCHEMA_REF, cash_source, select_daily_cash_diagnostic, validate_diagnostic,
)

AT = "2026-11-18T01:49:10+00:00"
END = "2026-09-30"


def inputs():
    def flow(name, value):
        return FiledFact(name, value, None, "2026-01-01", END, None, unit="iso4217:TWD", context_id="test-ytd")
    cfo = flow("ifrs-full:CashFlowsFromUsedInOperatingActivities", 12000)
    cash = replace(cfo, concept="ifrs-full:CashAndCashEquivalents", numeric_value=11000,
                   start_date=None, end_date=None, instant=END, context_id="test-instant")
    filing = FiledFinancials(2026, 3, AT, 1, (cfo, cash, replace(cfo, end_date="2025-09-30"),
        replace(cfo, dimensions=(("axis", "segment"),))), content_sha256=identity("SYNTHETIC_ONLY"),
        source_url="https://test.invalid/synthetic", statement_scope="individual",
        period_end=END, taxonomy_schema_refs=(SCHEMA_REF,))
    src = dict(symbol="TEST", market="TPEX", source="MOPS_IXBRL", source_url=filing.source_url,
        content_sha256=filing.content_sha256, revision_id=filing.content_sha256, available_at=AT,
        period_end=END, scope="individual", currency="TWD", unit="thousand", flow_basis="YTD",
        cash=11., cfo=12., field_evidence={"cash": {"revision_number": 1}})
    q = dict(financial_safety_source=src, cutoff_at=AT, status="DATA_INSUFFICIENT",
        financial_safety={"cash_checks": []}, reason_codes=["FINANCIAL_CASH_RECONCILIATION_UNVERIFIED"])
    return filing, q


def test_only_matching_original_cash_contexts_and_no_quality_override():
    f, q = inputs()
    before = deepcopy(q)
    p = cash_source(f, symbol="TEST", market="TPEX")
    assert len(p["contexts"]["cfo"]) == 1
    d = select_daily_cash_diagnostic({f.content_sha256: p}, q, cutoff=AT)
    assert d["amounts"]["cfo"] == 12 and d["amounts"]["cash"] == 11
    assert d["checks"]["CASH_ACTIVITY_BRIDGE"]["state"] == "UNKNOWN"
    assert d["field_states"]["cash_fx_effect"] == "NOT_REPORTED"
    assert not d["replaces_native_quality"] and not d["entry_authority"] and q == before
    report = {"envelope": {"event": {"cutoff_at": AT}}, "diagnostics": {
        "rule_baseline": {"policy": {"policy_version": BASELINE}}, "quality": q, DIAGNOSTIC: d}}
    validate_diagnostic(report)
    d["checks"]["CASH_ACTIVITY_BRIDGE"]["state"] = "PASS"
    with pytest.raises(ValueError, match="DIAGNOSTIC_INVALID"):
        validate_diagnostic(report)


@pytest.mark.parametrize("edit", [{"market": "TWSE"}, {"available_at": "2026-11-19T00:00:00Z"},
    {"revision_number": 2}, {"source_url": "https://test.invalid/other"}, {"period_end": "2026-06-30"}])
def test_contradictory_source_binding_fails_even_when_indexed_under_selected_hash(edit):
    f, q = inputs()
    p = cash_source(f, symbol="TEST", market="TPEX")
    with pytest.raises(ValueError, match="ORIGINAL_BINDING_INVALID"):
        select_daily_cash_diagnostic({f.content_sha256: dict(p, **edit)}, q, cutoff=AT)


def test_unsupported_evidence_is_not_compared_or_substituted():
    f, q = inputs()
    assert cash_source(replace(f, statement_scope="consolidated"), symbol="TEST", market="TPEX") is None
    assert cash_source(replace(f, taxonomy_schema_refs=()), symbol="TEST", market="TPEX") is None
    p = cash_source(f, symbol="TEST", market="TPEX")
    assert select_daily_cash_diagnostic({"other": p}, q, cutoff=AT) is None
    q["financial_safety_source"]["field_evidence"] = {}
    assert select_daily_cash_diagnostic({f.content_sha256: p}, q, cutoff=AT) is None


def test_conflicting_or_unverified_currency_is_never_treated_as_zero():
    f, q = inputs()
    for alternate in (replace(f.facts[0], numeric_value=8000), replace(f.facts[0], unit="iso4217:USD")):
        p = cash_source(replace(f, facts=f.facts + (alternate,)), symbol="TEST", market="TPEX")
        d = select_daily_cash_diagnostic({f.content_sha256: p}, q, cutoff=AT)
        assert d["amounts"]["cfo"] is None
        assert d["checks"]["CASH_ACTIVITY_BRIDGE"]["state"] == "UNKNOWN"


def test_cash_only_reader_keeps_requested_market_and_does_not_change_legacy_proofs(tmp_path, monkeypatch):
    from application.fundamental_service import MopsFundamentalService
    from domain.les_v7 import individual_cash_r28
    from domain.les_v7.financial_sources import ixbrl_record_r2
    from tests.fundamentals.test_ttm_audit import cache
    repo = cache(tmp_path / "mops")
    records = tuple(ixbrl_record_r2("2330", f, market="TPEX", original_verified=True)
                    for f in repo.load_filed_financials("2330", AT))
    service = object.__new__(MopsFundamentalService)
    service.repository = repo
    prev = service.load_v7_financial_sources("2330", as_of=AT, records=records, market="TPEX")
    seen = []
    build = individual_cash_r28.cash_source
    def inspect(filing, *, symbol, market):
        seen.append((filing.fiscal_year, filing.quarter, market))
        return build(filing, symbol=symbol, market=market)
    monkeypatch.setattr(individual_cash_r28, "cash_source", inspect)
    updated = service.load_v7_financial_sources("2330", as_of=AT, records=records, market="TPEX",
                                                cash_diagnostic_r28=True)
    assert seen and {m for _, _, m in seen} == {"TPEX"} and len(set(seen)) == 1
    assert set(updated) == set(prev) | {"financial_cash_sources_r28"}
    assert {k: updated[k] for k in prev} == prev
