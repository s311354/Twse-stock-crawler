"""Post-decision observation only: an opening inside the band is not a simulated fill."""
import argparse
from contextlib import closing
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from zoneinfo import ZoneInfo

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from application.replay_contracts import digest
from infrastructure.research_archive import write_once


def observe(db, row):
    # Only a verified immediate calendar successor is unambiguous without an
    # additional holiday/closure certificate. Never infer sessions by weekday.
    day = date.fromisoformat(row["signal_date"]) + timedelta(days=1)
    scheduled = datetime.combine(day, time(9), ZoneInfo("Asia/Taipei"))
    at = datetime.fromisoformat(row["cutoff"])
    if at.utcoffset() is None:
        raise ValueError("MISSING_DECISION_TIME_ZONE")
    result = dict(symbol=row["symbol"], signal_date=row["signal_date"], cutoff=row["cutoff"],
                  report_sha256=row["report_sha256"], band=row["reference_plan"]["band"], fills_verified=False,
                  session_checked=day.isoformat(), state="UNKNOWN", inputs=[])
    prices = []
    for market in ("13", "ALLBUT0999"):
        item = db.execute("SELECT payload_json,cached_at_epoch FROM market_history_cache WHERE trade_date=? "
                          "AND dataset='STOCK_TABLE' AND market_type=? AND schema_version=1",
                          (day.strftime("%Y%m%d"),market)).fetchone()
        if item is None:
            return dict(result, reason="NEXT_CALENDAR_DAY_DATA_MISSING_NOT_ASSUMED_OPEN")
        raw, epoch = item
        observed = datetime.fromtimestamp(epoch, timezone.utc)
        result["inputs"].append(dict(market_type=market, schema_version=1, stored_at=observed.isoformat(),
            payload_sha256=hashlib.sha256(raw.encode()).hexdigest()))
        if observed < datetime.combine(day, time(13,30), scheduled.tzinfo):
            return dict(result, reason="NOT_A_POSTCLOSE_OBSERVATION")
        entries = [v for v in json.loads(raw) if isinstance(v,list) and v and v[0] == row["symbol"]]
        if len(entries) != 1 or len(entries[0]) != 16:
            return dict(result, reason="MISSING_OR_AMBIGUOUS_SYMBOL_ROW")
        try:
            price = Decimal(str(entries[0][5]).replace(",", ""))
        except InvalidOperation:
            return dict(result, reason="OPEN_UNVERIFIED")
        if not price.is_finite() or price <= 0:
            return dict(result, reason="OPEN_UNVERIFIED")
        prices.append(price)
    if prices[0] != prices[1]:
        return dict(result, reason="TABLE_PRICE_CONFLICT")
    lo,hi = map(lambda v:Decimal(str(v)), result["band"])
    return dict(result, state="FINAL_DAILY_OPEN_OBSERVED", price_per_share=str(prices[0]),
                open_in_band=lo <= prices[0] <= hi, decision_before_open=at < scheduled,
                official_session_open=scheduled.isoformat(), quote_at_decision="NOT_VERIFIED",
                execution="NO_ORDER_NO_FILL_ASSERTION")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("paired", "market_db", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    paired = json.loads(a.paired.read_bytes())
    if paired["schema"] != "les-r29-paired-research/v1" or paired["new_authorizations"] is not False:
        raise ValueError("INVALID_PAIRED_STUDY")
    with closing(sqlite3.connect(a.market_db.resolve().as_uri()+"?mode=ro",uri=True)) as db:
        db.execute("BEGIN")
        rows = [observe(db,r) for r in paired["rows"] if r["r29_starter"]["decision"] in {"BUY","BUY_SMALL"}]
    write_once(a.output, dict(schema="r29-postdecision-open/v1", paired_id=digest(paired),
               used_for_scoring=False, source_kind="LOCAL_FINAL_DAILY_TABLES_NOT_OPENING_QUOTES", rows=rows))


if __name__ == "__main__":
    main()
