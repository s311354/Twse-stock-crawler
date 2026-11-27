"""Does not require an R31 deployment or any real account, filing or quote."""
from copy import deepcopy

import pytest

from application.replay_contracts import digest
from domain.les_v7.contracts import identity
from examples.research.compare_r30_selloff import policy
from examples.research.verify_r31_session import bind
from infrastructure.storage.report_evidence import SCHEMA


def inputs():
    ref = dict(symbol="TEST", signal_date="2026-11-20", report_sha256="a"*64, schema=SCHEMA)
    stale = dict(ref, symbol="TEST_STALE", signal_date="2026-11-19", report_sha256="b"*64)
    manifest = dict(storage_schema="daily-reports/v2", reports=[ref], stale_reports=[stale])
    paired = dict(manifest_id=digest(manifest), schema="verified-selloff-study/v1",
                  policy=policy(), policy_id=identity(policy()), population=2, rows=deepcopy([ref,stale]))
    return manifest, paired


def verify(m, p):
    return bind(m,p,manifest_id=digest(m),paired_id=digest(p),count=2)


def test_keeps_every_symbol_including_stale():
    m, p = inputs()
    assert [r["symbol"] for r, _ in verify(m,p)] == ["TEST","TEST_STALE"]


@pytest.mark.parametrize("key,value", [("signal_date","2026-11-21"),("report_sha256","c"*64),
                                        ("symbol","TEST_STALE")])
def test_no_date_substitution_mixed_references_or_duplicates(key, value):
    m, p = inputs()
    p["rows"][0][key] = value
    with pytest.raises(ValueError):
        verify(m,p)


def test_rejects_wrong_dataset_or_unapproved_threshold():
    m, p = inputs()
    with pytest.raises(ValueError, match="EVIDENCE_MISMATCH"):
        bind(m,p,manifest_id=digest(m),paired_id="0"*64,count=2)
    p["policy"]["thresholds"] = [0.]
    with pytest.raises(ValueError, match="EVIDENCE_MISMATCH"):
        verify(m,p)
