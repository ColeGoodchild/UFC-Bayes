import importlib.util
import json
from datetime import datetime,timedelta,timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from ufc_predictor.operations.collection import CollectionLedger,CollectionBlocked

spec=importlib.util.spec_from_file_location('collector',Path(__file__).parents[1]/'scripts/collect_odds_api.py')
collector=importlib.util.module_from_spec(spec);spec.loader.exec_module(collector)


@pytest.fixture
def clock():
    value=[datetime(2026,10,8,17,tzinfo=timezone.utc)]
    return value


def ledger(tmp_path,clock,**kwargs):
    return CollectionLedger(tmp_path/'ops.sqlite3',clock=lambda:clock[0],**kwargs)


def response(status=200,remaining='498',retry=None):
    headers={'x-requests-remaining':remaining,'x-requests-used':'2','x-requests-last':'1'}
    if retry:headers['Retry-After']=retry
    return SimpleNamespace(status_code=status,headers=headers,json=lambda:[])


def test_seed_and_reservation_survive_restart(tmp_path,clock):
    (tmp_path/'snapshot.json').write_text(json.dumps(dict(collected_at='2026-10-08T16:00:00Z',quota={'x-requests-remaining':'499'})))
    store=ledger(tmp_path,clock);store.seed_snapshot(tmp_path)
    run=store.begin('us');store.reserve_attempt(run)
    reopened=ledger(tmp_path,clock)
    reopened.seed_snapshot(tmp_path)
    assert reopened.status()['quota']['remaining']==498
    assert len(reopened.status()['attempts'])==1
    with pytest.raises(CollectionBlocked,match='active'):reopened.begin('us')
    store.finish(run,'failed');clock[0]+=timedelta(minutes=30)
    with pytest.raises(CollectionBlocked,match='cooldown'):reopened.begin('us')


def test_monthly_daily_and_provider_reserve(tmp_path,clock):
    store=ledger(tmp_path,clock,monthly_limit=2,daily_limit=1,cooldown_hours=0)
    run=store.begin('us');store.reserve_attempt(run);store.finish(run,'succeeded')
    with pytest.raises(CollectionBlocked,match='daily'):store.begin('us')
    clock[0]+=timedelta(days=1)
    run=store.begin('us');store.reserve_attempt(run);store.finish(run,'succeeded')
    clock[0]+=timedelta(days=1)
    with pytest.raises(CollectionBlocked,match='monthly'):store.begin('us')
    clock[0]=datetime(2026,11,1,tzinfo=timezone.utc)
    run=store.begin('us');attempt=store.reserve_attempt(run)
    store.response(attempt,'received',{'x-requests-remaining':'50'},200);store.finish(run,'succeeded')
    clock[0]+=timedelta(days=1)
    with pytest.raises(CollectionBlocked,match='reserve'):store.begin('us')


def test_bounded_retry_records_every_attempt(tmp_path,clock):
    store=ledger(tmp_path,clock);run=store.begin('us');calls=[];delays=[]
    def get(*args,**kwargs):
        calls.append(kwargs)
        return response(503,'498','1') if len(calls)==1 else response(200,'497')
    _,data=collector.fetch('secret', 'us',store,run,2,get=get,sleep=delays.append)
    store.finish(run,'succeeded')
    assert data==[] and len(calls)==2 and delays==[1]
    assert calls[0]['params']['markets']=='h2h' and calls[0]['allow_redirects'] is False
    assert len(store.status()['attempts'])==2
    assert store.status()['quota']['remaining']==497
    assert 'secret' not in json.dumps(store.status())


def test_network_error_never_retried_or_logged_with_secret(tmp_path,clock):
    store=ledger(tmp_path,clock);run=store.begin('us');calls=[]
    def get(*args,**kwargs):
        calls.append(1);raise requests.Timeout('https://host/?apiKey=SECRET')
    with pytest.raises(collector.CollectionError,match='No automatic retry') as error:
        collector.fetch('SECRET','us',store,run,3,get=get,sleep=lambda _:None)
    assert len(calls)==1
    assert 'SECRET' not in str(error.value)+json.dumps(store.status())
    assert store.status()['attempts'][0]['status']=='network_uncertain'


@pytest.mark.parametrize('status,retry',[(401,None),(403,None),(429,'60'),(503,'invalid')])
def test_nonretryable_or_long_delay_stops(tmp_path,clock,status,retry):
    store=ledger(tmp_path,clock);run=store.begin('us');calls=[]
    def get(*args,**kwargs):calls.append(1);return response(status,retry=retry)
    with pytest.raises(collector.CollectionError):collector.fetch('secret','us',store,run,3,get=get,sleep=lambda _:pytest.fail('unexpected wait'))
    assert len(calls)==1


def test_expired_lease_retains_reserved_credit(tmp_path,clock):
    store=ledger(tmp_path,clock,cooldown_hours=0);run=store.begin('us');store.reserve_attempt(run)
    clock[0]+=timedelta(minutes=6)
    other=store.begin('us')
    assert other!=run and len(store.status()['attempts'])==1
    assert any(r['status']=='interrupted' for r in store.status()['runs'])
    with pytest.raises(CollectionBlocked,match='lease'):store.reserve_attempt(run)


def test_budget_rechecked_before_retry(tmp_path,clock):
    store=ledger(tmp_path,clock,daily_limit=1);run=store.begin('us');calls=[]
    def get(*args,**kwargs):calls.append(1);return response(503)
    with pytest.raises(CollectionBlocked,match='daily'):collector.fetch('secret','us',store,run,3,get=get,sleep=lambda _:None)
    assert len(calls)==1


def test_collect_saves_snapshot_and_logs_success_without_secret(tmp_path,clock,monkeypatch,capsys):
    store=ledger(tmp_path,clock)
    monkeypatch.setattr(collector,'fetch',lambda key,region,ledger,run_id,max_attempts:(response(),[]))
    path=collector.collect('SECRET','us',tmp_path,store)
    assert json.loads(path.read_text())['events']==[]
    assert path.with_suffix('.csv').exists()
    assert store.status()['runs'][0]['status']=='succeeded'
    assert 'SECRET' not in capsys.readouterr().out+json.dumps(store.status())
    with pytest.raises(CollectionBlocked,match='cooldown'):collector.collect('SECRET','us',tmp_path,store)


def test_collect_sanitizes_unexpected_failure(tmp_path,clock,monkeypatch):
    store=ledger(tmp_path,clock)
    def broken(*args,**kwargs):raise RuntimeError('apiKey=SECRET')
    monkeypatch.setattr(collector,'fetch',broken)
    with pytest.raises(collector.CollectionError) as error:collector.collect('SECRET','us',tmp_path,store)
    assert 'SECRET' not in str(error.value)+json.dumps(store.status())
    assert store.status()['runs'][0]['status']=='interrupted'
