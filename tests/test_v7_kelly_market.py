"""Offline real archive plumbing with explicitly synthetic raw market rows."""
import hashlib
import json
import sqlite3
import pytest
from tests.test_v7_scope_calendar import scoped
from infrastructure.les_v7_kelly_market import export_elec_scope_market,select_profile_row,materialize_full_market_support


def test_official_profile_priority_does_not_merge_pe_or_override_price_conflict():
    row=['1471','SYNTHETIC','1000','10','10000','10.00','10.20','9.90','10.10','+','.10','10.10','2','10.15','3','']
    all_row=list(row);all_row[15]='0.00'
    assert select_profile_row(('ALLBUT0999',all_row),('13',row))==('13',row)
    assert select_profile_row(('13',row),('ALLBUT0999',all_row))==('13',row)
    changed=list(row);changed[8]='10.15'
    assert select_profile_row(('13',row),('ALLBUT0999',changed))==('13',row)
    with pytest.raises(ValueError,match='BAR_CONFLICT'):select_profile_row(('13',row),('13',changed))
    with pytest.raises(ValueError,match='PROFILE_ROW_CONFLICT'):select_profile_row(('13',row),('13',all_row))


def test_export_preserves_scope_rows_benchmark_calendar_and_originals(scoped,tmp_path):
    inputs,manifest=scoped
    before=hashlib.sha256(inputs['cache'].read_bytes()).hexdigest()
    target=tmp_path/'export.sqlite3'
    result=export_elec_scope_market(manifest,target,evaluation_cutoff='2026-08-06T13:30:00+08:00',allow_synthetic=True)
    assert result['scope']['symbols']==inputs['symbols']
    assert result['calendar']['days']['2026-08-01']=='CLOSED'
    with sqlite3.connect(target) as connection,sqlite3.connect(inputs['cache']) as original:
        assert connection.execute('select count(*) from market_history_cache').fetchone()==(8,)
        selected=json.loads(connection.execute("select payload_json from market_history_cache where trade_date='20260803' and dataset='STOCK_TABLE'").fetchone()[0])
        raw=json.loads(original.execute("select payload_json from market_history_cache where trade_date='20260803' and dataset='STOCK_TABLE'").fetchone()[0])
        assert selected==raw
    assert hashlib.sha256(inputs['cache'].read_bytes()).hexdigest()==before
    with pytest.raises(ValueError,match='ALREADY_EXISTS'):
        export_elec_scope_market(manifest,target,evaluation_cutoff='2026-08-06T13:30:00+08:00',allow_synthetic=True)


def test_real_calibration_path_refuses_synthetic_or_changed_archive(scoped,tmp_path):
    inputs,manifest=scoped
    target=tmp_path/'never-created.sqlite3'
    with pytest.raises(ValueError,match='REAL_FIXED_SCOPE_REQUIRED'):
        export_elec_scope_market(manifest,target,evaluation_cutoff='2026-08-06T13:30:00+08:00')
    assert not target.exists()
    value=json.loads(manifest.read_text());value['body']['universe']=[];manifest.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        export_elec_scope_market(manifest,target,evaluation_cutoff='2026-08-06T13:30:00+08:00',allow_synthetic=True)


def test_exported_full_market_namespace_prevents_native_http_for_missing_sector_names(scoped,tmp_path):
    from tests.test_stockanalysis import CapturingTwseCrawler,DummyStockType
    from infrastructure.storage.market_history_cache import SQLiteMarketHistoryCache
    inputs,manifest=scoped;target=tmp_path/'with-context.sqlite3'
    export_elec_scope_market(manifest,target,evaluation_cutoff='2026-08-06T13:30:00+08:00',allow_synthetic=True)
    with sqlite3.connect(target) as connection:
        rows=json.loads(connection.execute("SELECT payload_json FROM market_history_cache WHERE dataset='STOCK_TABLE' AND market_type='13' AND trade_date='20260803'").fetchone()[0])
        for row in rows:
            connection.execute('INSERT INTO market_projection_lineage VALUES(?,?,?,?)',('20260803',str(row[0]),'ALLBUT0999',json.dumps(row)))
        materialize_full_market_support(connection)
        connection.execute("UPDATE market_history_cache SET payload_json=? WHERE dataset='STOCK_TABLE' AND market_type='13' AND trade_date='20260803'",(json.dumps(rows[:-1]),))
    # A known stock moved out of sector 13, plus an absent/unlisted name. Both
    # use the actual crawler's explicit-symbol fallback with zero HTTP calls.
    requested=inputs['symbols']+['2881']
    crawler=CapturingTwseCrawler(len(requested),market_history_cache=SQLiteMarketHistoryCache(target))
    crawler.explicit_stock_numbers=set(requested);crawler.iso_scheduled_times=['2026-08-03']
    crawler.get_twse_daily_stocks('SYNTHETIC',DummyStockType,requested)
    assert crawler.twse_client.stock_calls==[]
    assert [symbol for symbol in crawler.stocknumbers if symbol]==inputs['symbols']
    assert crawler.stocknumbers[-1]==''  # no invented historical security/quote
