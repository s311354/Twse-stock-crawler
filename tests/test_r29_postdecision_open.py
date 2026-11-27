from datetime import datetime
import json
import sqlite3

import pytest

from examples.research.audit_r29_open import observe


@pytest.fixture
def example():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE market_history_cache(trade_date,dataset,market_type,schema_version,payload_json,cached_at_epoch)")
    data = json.dumps([["0000","test",0,0,0,"50.0"]+[None]*10])
    at = int(datetime.fromisoformat("2026-11-19T08:00:00+08:00").timestamp())
    for market in ("13","ALLBUT0999"):
        db.execute("INSERT INTO market_history_cache VALUES('20261118','STOCK_TABLE',?,1,?,?)", (market,data,at))
    yield db, dict(symbol="0000", signal_date="2026-11-17", cutoff="2026-11-18T01:49:00Z",
                   report_sha256="synthetic", reference_plan=dict(band=[49., 50.]))
    db.close()


def test_postdecision_price_is_not_an_opening_fill(example):
    r = observe(*example)
    assert r["open_in_band"] is True and r["decision_before_open"] is False
    assert not r["fills_verified"] and r["quote_at_decision"] == "NOT_VERIFIED"
    db,row = example
    assert not observe(db, dict(row,reference_plan=dict(band=[51.,52.])))["open_in_band"]


@pytest.mark.parametrize("change", [
    "DELETE FROM market_history_cache WHERE market_type='ALLBUT0999'",
    "UPDATE market_history_cache SET cached_at_epoch=0",
    "UPDATE market_history_cache SET payload_json=replace(payload_json,'50.0','51.0') WHERE market_type='13'",
    "UPDATE market_history_cache SET payload_json=replace(payload_json,'50.0','NaN')",
    "UPDATE market_history_cache SET payload_json='[]'",
])
def test_missing_conflicting_or_unverified_open_is_unknown(example,change):
    db,row = example
    db.execute(change)
    assert observe(db,row)["state"] == "UNKNOWN"
