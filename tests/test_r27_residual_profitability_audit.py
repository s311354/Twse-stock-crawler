"""Regression tests for the offline residual ledger, not production Quality policy."""
from hashlib import sha256
import sqlite3
from types import SimpleNamespace

import pytest

from examples.research.audit_r27_profitability import NATIVE_CHECKS, margin, operand, original


AT = "2026-11-05T02:49:06+00:00"
CUTOFF = "2026-11-18T01:49:10+00:00"
START, END = "2026-01-01", "2026-09-30"
DIGEST = "f" * 64


def packet(field="net_income"):
    eps = field == "basic_eps"
    unit = "iso4217:TWD/xbrli:shares" if eps else "iso4217:TWD"
    context = dict(concept="ifrs-full:BasicEarningsLossPerShare" if eps else "ifrs-full:ProfitLoss",
        context_id="YTD3", start_date=START, end_date=END, dimensions=[], unit=unit,
        numeric_value=0 if eps else -1000)
    header = dict(symbol="2455", market="TWSE", source="MOPS_IXBRL", source_url="https://mops.example/doc",
        content_sha256=DIGEST, revision_id=DIGEST, scope="individual", currency="TWD",
        unit="thousand", flow_basis="YTD", period_end=END, available_at=AT)
    proof = dict(header, basis="YTD", start_date=START, end_date=END, unit="TWD/share" if eps else "thousand",
        status="RESOLVED", reason="REPORTED_EXACT_CONTEXT", inputs=[], contexts=[context])
    proof.pop("symbol")  # The immutable native field-receipt projection omits the symbol.
    observed = 0 if eps else -1
    check = dict(header, value=observed, status="VERIFIED_REPORTED", evidence_level="CANONICAL_ORIGINAL",
        value_unit="TWD/share" if eps else "TWD thousand", checks=dict.fromkeys(NATIVE_CHECKS, True),
        field=field, period="2026Q3", basis="YTD", evidence=proof)
    return dict(check=check, observed=observed, period="2026Q3", header=header,
        meta=dict(start_date=START, end_date=END), facts=[SimpleNamespace(**context)], source_errors=[])


@pytest.mark.parametrize("field", ["net_income", "basic_eps"])
def test_zero_eps_and_period_loss_are_verified_without_positive_gate(field):
    node = operand(field, **packet(field))
    assert node["status"] == "VERIFIED"
    assert node["verified_value"] == (0 if field == "basic_eps" else -1)


@pytest.mark.parametrize("mutation", ["pre_tax", "different_unit", "older_period", "scope", "derived",
                                      "conflict", "cross_issuer", "cross_revision", "native_check", "no_original"])
def test_failed_proof_keeps_observation_unverified(mutation):
    p = packet()
    raw = p["facts"][0]
    if mutation == "pre_tax":
        raw.concept = "ifrs-full:ProfitLossBeforeTax"
    elif mutation == "different_unit":
        raw.unit = "iso4217:USD"
    elif mutation == "older_period":
        raw.start_date = "2025-01-01"
    elif mutation == "scope":
        p["check"]["evidence"]["scope"] = "consolidated"
    elif mutation == "derived":
        p["check"]["basis"] = "TTM"
    elif mutation == "conflict":
        p["facts"].append(SimpleNamespace(**{**vars(raw), "numeric_value": 1000}))
    elif mutation == "cross_issuer":
        p["check"]["symbol"] = "3702"
    elif mutation == "cross_revision":
        p["check"]["evidence"]["revision_id"] = "other"
    elif mutation == "native_check":
        del p["check"]["checks"]["version"]
    else:
        p["source_errors"] = ["ORIGINAL_FILE_MISSING_OR_OUTSIDE_RAW_STORE"]
    result = operand("net_income", **p)
    assert result["status"] == "OBSERVED_NOT_VERIFIED"
    assert result["observed_value"] == -1 and result["verified_value"] is None


def test_margins_never_substitute_missing_values_or_different_denominator():
    ops = {"revenue":{"verified_value":100}, "operating_income":{"verified_value":20},
           "cost_of_revenue":{"verified_value":90}}
    assert margin("gross_margin", ops, .10)["verified_value"] == .10
    assert margin("operating_margin", ops, .20)["verified_value"] == .20
    assert margin("gross_margin", ops, .11)["verified_value"] is None
    ops["cost_of_revenue"]["verified_value"] = None
    assert margin("gross_margin", ops, .10)["status"] == "OBSERVED_NOT_VERIFIED"
    assert margin("gross_margin", ops, None)["status"] == "MISSING"
    ops["revenue"]["verified_value"] = 0
    assert margin("operating_margin", ops, .20)["reasons"] == ["REVENUE_NOT_POSITIVE"]


def test_original_catalog_no_hindsight_no_cross_issuer_and_no_hash_substitution(tmp_path):
    source = packet()["header"]
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE filings(symbol, fiscal_year, quarter, content_sha256, source_url,
        raw_path, statement_scope, available_at, fetched_at, availability_source, period_end, revision_number)""")
    path = tmp_path / "raw" / "filing.html"
    path.parent.mkdir()
    path.write_bytes(b"original")
    source["content_sha256"] = source["revision_id"] = sha256(path.read_bytes()).hexdigest()
    db.execute("INSERT INTO filings VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", (
        "2455", 2026, 3, source["content_sha256"], source["source_url"], "raw/filing.html",
        "individual", AT, AT, "FIRST_OBSERVED_DOWNLOAD", END, 1))
    def inspect(symbol="2455", cutoff=CUTOFF):
        return original(db, tmp_path, source, symbol, "2026Q3", cutoff)
    assert inspect()[0]["original_hash_verified"]
    assert inspect(cutoff="2026-10-01T00:00:00Z")[2] == ["SOURCE_NOT_OBSERVED_BY_CUTOFF"]
    assert inspect(symbol="2455A")[2] == ["FILING_IDENTITY_OR_BASIS_UNVERIFIED"]
    path.write_bytes(b"replacement")
    assert inspect()[2] == ["ORIGINAL_FILE_HASH_MISMATCH"]
    db.close()
