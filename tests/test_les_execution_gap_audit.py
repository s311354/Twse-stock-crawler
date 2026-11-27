"""A missing quote can be explained, but a one-sided book has no numeric spread."""
from contextlib import closing
import json
import sqlite3

import pytest

from examples.audit_les_execution_gaps import explain_quote, retained_quote


DAY, SYMBOL, CUTOFF = "2026-11-17", "2368", "2026-11-18T01:49:10Z"
RAW = ["2368", "金像電", "10,894,808", "25,001", "9,319,373,516",
       "835.00", "893.00", "835.00", "835.00", "-", "92.00", "--", "0", "835.00", "473", "25.04"]
BAR = {"Date": DAY, "Volume": 10894808, "Trades": 25001, "Amount": 9319373516.,
       "Open": 835., "High": 893., "Low": 835., "Close": 835., "Bid": None, "Ask": 835.}


def test_raw_no_displayed_bid_is_not_a_spread_or_certified_limit_price():
    explanation = explain_quote(RAW, day=DAY, market_bar=BAR, quote_bar=BAR.copy())
    assert explanation["reason"] == "ONE_SIDED_FINAL_QUOTE_NO_DISPLAYED_BID"
    assert explanation["price_limit_status"] == "NOT_CERTIFIED_BY_QUOTE_ROWS"
    assert explanation["close_equals_low_and_ask"] is True
    assert not {"spread", "state", "authorized"} & explanation.keys()


@pytest.mark.parametrize("index,value", [(11, ""), (11, None), (12, "--"), (12, "3"), (14, "0")])
def test_incomplete_or_contradictory_depth_does_not_prove_one_sided(index, value):
    raw = RAW.copy()
    raw[index] = value
    assert explain_quote(raw, day=DAY, market_bar=BAR, quote_bar=BAR)["reason"] == "MISSING_BID_CAUSE_NOT_CONFIRMED"


def test_mismatched_report_or_valid_bid_must_not_be_explained_as_missing():
    with pytest.raises(ValueError, match="FROZEN_ROW_MISMATCH"):
        explain_quote(RAW, day=DAY, market_bar=BAR, quote_bar=dict(BAR, Amount=1000))
    with pytest.raises(ValueError, match="FROZEN_ROW_MISMATCH"):
        explain_quote(RAW, day="2026-11-16", market_bar=BAR, quote_bar=BAR)
    raw = RAW.copy()
    raw[11] = "834.00"
    with pytest.raises(ValueError, match="RAW_BID_NOT_MISSING"):
        explain_quote(raw, day=DAY, market_bar=BAR, quote_bar=BAR)


@pytest.mark.parametrize("case,error", [(None, None), ("after", "AFTER_CUTOFF"),
    ("missing", "MISSING_OR_DUPLICATE_TABLE"), ("duplicate", "DUPLICATE_OR_MALFORMED"),
    ("different", "SOURCE_CONFLICT")])
def test_cross_checks_distinct_precutoff_cache_tables(case, error):
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("""CREATE TABLE market_history_cache (trade_date, dataset, schema_version,
            market_type, payload_json, cached_at_epoch)""")
        epoch = 1794960103
        for market in ("13", "ALLBUT0999"):
            raw, recorded = [RAW.copy()], epoch
            if market == "ALLBUT0999":
                if case == "after": recorded += 86400
                if case == "missing": continue
                if case == "duplicate": raw.append(raw[0])
                if case == "different": raw[0][12] = "1"
            db.execute("INSERT INTO market_history_cache VALUES (?,?,?,?,?,?)",
                (DAY.replace("-", ""), "STOCK_TABLE", 1, market, json.dumps(raw), recorded))
        if error:
            with pytest.raises(ValueError, match=error):
                retained_quote(db, DAY, SYMBOL, CUTOFF)
        else:
            row, sources = retained_quote(db, DAY, SYMBOL, CUTOFF)
            assert row == RAW
            assert [r["market_type"] for r in sources] == ["13", "ALLBUT0999"]
            assert len({r["raw_row_sha256"] for r in sources}) == 1
