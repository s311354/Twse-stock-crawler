"""Export existing verified ELEC bars for an isolated Kelly account experiment.

No collection, fitting or rewriting of the source cache. The fixed scope owns
the universe and raw rows; the native calendar verifier owns OPEN/CLOSED.
"""
import json
import sqlite3
from datetime import date
from pathlib import Path

from infrastructure.les_v7_scope_training import inspect_elec_scope_freeze
from infrastructure.les_v7_scope_calendar import inspect_elec_scope_calendar
from infrastructure.les_v7_dataset_scope import _load_bound_scope_shard
from infrastructure.les_v7_training_source import _technical_values,_number


def materialize_full_market_support(connection):
    """Retain the scope's original ALLBUT0999 rows for explicit-symbol lookup.

    The crawler needs this second cache namespace even for securities that did
    not exist on an old session. Missing that namespace must not cause an HTTP
    request or a claim that today's whole universe traded in the past.
    """
    dates=[];current=None;rows={}
    def flush(day,rows):
        dates.append(day)
        connection.execute('INSERT OR IGNORE INTO market_history_cache VALUES(?,?,?,1,?,0)',
            (day,'STOCK_TABLE','ALLBUT0999',json.dumps(list(rows.values()),separators=(',',':'))))
    # Stream the covering primary-key order once. Repeated date lookups over
    # the large raw-row lineage index are costly on external volumes.
    for day,symbol,serialized in connection.execute("SELECT day,symbol,raw_row FROM market_projection_lineage WHERE source_type='ALLBUT0999' ORDER BY day,symbol"):
        if current is not None and day!=current:
            flush(current,rows);rows={}
        current=day;row=json.loads(serialized)
        if symbol in rows and rows[symbol]!=row:raise ValueError('KELLY_FULL_MARKET_SOURCE_CONFLICT')
        rows[symbol]=row
    if current is not None:flush(current,rows)
    return dates


def complete_full_market_support(database, calendar_file, *, root, progress=None):
    """Capture only missing context dates through the native official port.

    Never amend profile-13 execution/valuation prices, or treat absent context
    as a holiday. Originals and query/date/unit verification remain native.
    """
    from infrastructure.les_v7_market_final import collect_final_market,load_final_market,parse_final_market
    from application.research_evidence import verified_document
    from infrastructure.crawler.twse_http_client import TwseHttpClient,TwseHttpConfig
    client=TwseHttpClient(TwseHttpConfig(timeout_seconds=30,max_attempts=1,
        min_request_interval_seconds=1,allow_insecure_ssl_fallback=False))
    receipts=[]
    with sqlite3.connect(database) as connection:
        required={r[0] for r in connection.execute("SELECT trade_date FROM market_history_cache WHERE dataset='STOCK_TABLE' AND market_type='13'")}
        present={r[0] for r in connection.execute("SELECT trade_date FROM market_history_cache WHERE dataset='STOCK_TABLE' AND market_type='ALLBUT0999'")}
        for raw_day in sorted(required-present):
            day=date.fromisoformat(raw_day[:4]+'-'+raw_day[4:6]+'-'+raw_day[6:])
            if progress:progress('核對原生完整市場背景 '+day.isoformat())
            path=collect_final_market(calendar_file,start=day,end=day,root=Path(root)/day.isoformat(),max_requests=4,client=client)
            body,documents=load_final_market(path)
            if body['status']!='COMPLETE' or body['gaps'] or len(body['documents'])!=1:
                raise ValueError('KELLY_OFFICIAL_FULL_MARKET_CONTEXT_INCOMPLETE:'+day.isoformat()+':'+json.dumps(body['gaps'],ensure_ascii=False))
            entry=body['documents'][0]
            rows,_=parse_final_market(verified_document(entry['document'],document_reader=documents.read),day.isoformat())
            connection.execute('INSERT INTO market_history_cache VALUES(?,?,?,1,?,0)',
                (raw_day,'STOCK_TABLE','ALLBUT0999',json.dumps(rows,separators=(',',':'))))
            receipts.append(dict(date=day.isoformat(),manifestFile=str(path),manifestId=path.parent.name))
        present={r[0] for r in connection.execute("SELECT trade_date FROM market_history_cache WHERE dataset='STOCK_TABLE' AND market_type='ALLBUT0999'")}
        if not required<=present:raise ValueError('KELLY_FULL_MARKET_CONTEXT_GAPS')
    return receipts


def select_profile_row(previous, incoming, *, profile='13'):
    """Select the requested native official profile, never a favorable outcome.

    ALLBUT0999 and sector 13 can disagree on P/E or blank ancillary fields.
    Keep one COMPLETE original profile row, never fill fields from the other.
    Cross-profile totals can differ (including volume/trade value). The native
    ELEC CLI consumes profile 13; retain that WHOLE row and both raw variants.
    A conflict within one profile remains fatal; no fieldwise reconciliation.
    """
    old_type, old = previous
    new_type, new = incoming
    if old == new:
        return incoming if new_type == profile else previous
    if old_type != new_type and profile in (old_type,new_type):
        return incoming if new_type == profile else previous
    if _technical_values(old) != _technical_values(new):
        raise ValueError('KELLY_FIXED_BAR_CONFLICT')
    if old_type == new_type or profile not in (old_type, new_type):
        raise ValueError('KELLY_FIXED_PROFILE_ROW_CONFLICT')
    return incoming if new_type == profile else previous


def export_elec_scope_market(scope_file, target, *, evaluation_cutoff, progress=None, allow_synthetic=False):
    scope = inspect_elec_scope_freeze(scope_file, verify_sources=True)
    if scope['dataset_kind'] != 'RESEARCH' and allow_synthetic is not True:
        raise ValueError('KELLY_REAL_FIXED_SCOPE_REQUIRED')
    calendar = inspect_elec_scope_calendar(scope_file, evaluation_cutoff=evaluation_cutoff,
        start=scope['history_start'], end=scope['history_end'],allow_synthetic=allow_synthetic)
    if calendar['unknown_dates']:
        raise ValueError('KELLY_VERIFIED_CALENDAR_REQUIRED')
    path, target = Path(scope_file), Path(target)
    if target.exists():
        raise ValueError('KELLY_MARKET_EXPORT_ALREADY_EXISTS')
    target.parent.mkdir(parents=True, exist_ok=True)
    record = json.loads(path.read_text())
    universe = set(scope['symbols'])
    with sqlite3.connect(target) as connection:
        connection.execute('CREATE TABLE stock_rows(day TEXT,symbol TEXT,payload TEXT,market_type TEXT,PRIMARY KEY(day,symbol))')
        connection.execute('CREATE TABLE market_projection_lineage(day TEXT,symbol TEXT,source_type TEXT,raw_row TEXT,PRIMARY KEY(day,symbol,source_type,raw_row))')
        connection.execute('CREATE TABLE market_projection_conflicts(day TEXT,symbol TEXT,old_type TEXT,new_type TEXT,differing_columns TEXT)')
        connection.execute('CREATE TABLE other_rows(day TEXT,dataset TEXT,market_type TEXT,payload TEXT,PRIMARY KEY(day,dataset,market_type))')
        for chunk in record['body']['chunks']:
            _, _, payload = _load_bound_scope_shard(record['body'], path.parents[2], chunk)
            for bar in payload['bars']:
                if bar['dataset'] == 'STOCK_TABLE':
                    for row in bar['data']:
                        symbol = str(row[0])
                        if symbol not in universe:
                            continue
                        serialized=json.dumps(row,separators=(',', ':'))
                        values = (bar['date'], symbol, serialized, bar['market_type'])
                        connection.execute('INSERT OR IGNORE INTO market_projection_lineage VALUES(?,?,?,?)',
                            (bar['date'],symbol,bar['market_type'],serialized))
                        prior = connection.execute('SELECT payload,market_type FROM stock_rows WHERE day=? AND symbol=?', values[:2]).fetchone()
                        if prior:
                            if prior[0]!=serialized:
                                differences=[i for i,(a,b) in enumerate(zip(json.loads(prior[0]),row)) if a!=b]
                                connection.execute('INSERT INTO market_projection_conflicts VALUES(?,?,?,?,?)',
                                    (bar['date'],symbol,prior[1],bar['market_type'],json.dumps(differences)))
                            chosen=select_profile_row((prior[1],json.loads(prior[0])),(bar['market_type'],row),profile=record['body']['sector'])
                            if chosen[0]!=prior[1]:
                                connection.execute('UPDATE stock_rows SET payload=?,market_type=? WHERE day=? AND symbol=?',
                                    (serialized,bar['market_type'],bar['date'],symbol))
                        else:connection.execute('INSERT INTO stock_rows VALUES(?,?,?,?)', values)
                else:
                    values = (bar['date'], bar['dataset'], bar['market_type'], json.dumps(bar['data'], separators=(',', ':')))
                    prior = connection.execute('SELECT payload FROM other_rows WHERE day=? AND dataset=? AND market_type=?', values[:3]).fetchone()
                    if prior and prior[0] != values[3]:
                        raise ValueError('KELLY_FIXED_BENCHMARK_CONFLICT')
                    connection.execute('INSERT OR IGNORE INTO other_rows VALUES(?,?,?,?)', values)
            if progress:
                progress(chunk['index'] + 1, len(record['body']['chunks']))
        connection.execute('''CREATE TABLE market_history_cache(trade_date TEXT NOT NULL,dataset TEXT NOT NULL,
            market_type TEXT NOT NULL,schema_version INTEGER NOT NULL,payload_json TEXT NOT NULL,cached_at_epoch INTEGER NOT NULL,
            PRIMARY KEY(trade_date,dataset,market_type,schema_version))''')
        dates = [r[0] for r in connection.execute('SELECT DISTINCT day FROM stock_rows ORDER BY day')]
        for day in dates:
            rows = [json.loads(r[0]) for r in connection.execute('SELECT payload FROM stock_rows WHERE day=? ORDER BY symbol', (day,))]
            connection.execute('INSERT INTO market_history_cache VALUES(?,?,?,1,?,0)',
                (day, 'STOCK_TABLE', '13', json.dumps(rows, separators=(',', ':'))))
        for day,dataset,market_type,payload in connection.execute('SELECT day,dataset,market_type,payload FROM other_rows'):
            if dataset=='TAIEX':
                numeric=_number(json.loads(payload))
                if numeric is None or numeric<=0:raise ValueError('KELLY_FIXED_BENCHMARK_INVALID')
                payload=json.dumps(numeric)
            connection.execute('INSERT INTO market_history_cache VALUES(?,?,?,1,?,0)',(day,dataset,market_type,payload))
        connection.execute('DROP TABLE stock_rows')
        connection.execute('DROP TABLE other_rows')
        materialize_full_market_support(connection)
        projection=dict(version='OFFICIAL_NATIVE_PROFILE_ROW_PRIORITY_R1',
            preferredMarketType=record['body']['sector'],retainedRawVariants=True,
            ancillaryPolicy='WHOLE_OFFICIAL_PROFILE_ROW_NO_FIELD_MERGE',
            crossProfileDifferences='RETAIN_BOTH_AND_USE_NATIVE_ELEC_PROFILE_13',sameProfileConflicts='REJECT',
            recordedDifferences=connection.execute('SELECT count(*) FROM market_projection_conflicts').fetchone()[0])
        connection.execute('CREATE TABLE market_projection_metadata(payload TEXT)')
        connection.execute('INSERT INTO market_projection_metadata VALUES(?)',(json.dumps(projection),))
    # Re-verify the complete raw source after copying; never mix two vintages.
    if inspect_elec_scope_freeze(scope_file, verify_sources=True) != scope:
        raise ValueError('KELLY_FIXED_SCOPE_CHANGED')
    return dict(scope=scope, calendar=calendar,projection=projection,
        marketDates=[day[:4]+'-'+day[4:6]+'-'+day[6:] for day in dates])
