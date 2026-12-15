import json
import shutil
import sqlite3
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ufc_predictor.api.app import create_app
from ufc_predictor.storage.database import Database, IntegrityError

REPORTS = Path(__file__).parents[1]/'reports'


def fixture_reports(tmp_path):
    root=tmp_path/'reports'
    shutil.copytree(REPORTS/'prospective',root/'prospective')
    for name in ['symmetric_summary.json','final_holdout.json','calibration_summary.csv']:
        shutil.copy(REPORTS/name,root/name)
    return root


def test_idempotent_import_restart_and_backup(tmp_path):
    root=fixture_reports(tmp_path);db_path=tmp_path/'ledger.sqlite3'
    store=Database(db_path)
    result=store.import_reports(root)
    assert result['added_snapshots']==2
    assert result['events']==1 and result['fighters']==24
    assert result['predictions']==24 and result['quotes']==162
    assert store.import_reports(root)['added_snapshots']==0
    expected=store.snapshot(store.locks()[0])[0]
    backup=store.backup(tmp_path/'backup.sqlite3')
    restored=Database(backup)
    assert restored.stats()==store.stats()
    pd.testing.assert_frame_equal(restored.snapshot(store.locks()[0])[0],expected)
    with pytest.raises(ValueError,match='new file'):store.backup(backup)
    shutil.rmtree(root)
    # API starts from the persisted ledger even with the source report folder gone.
    client=TestClient(create_app(root,db_path))
    cards=client.get('/api/cards').json()['cards']
    assert len(cards)==2
    key=cards[0]['card_id']
    assert len(client.get('/api/cards/'+key).json()['fights'])==12
    assert len(client.get('/api/cards/'+key+'/odds').json()['quotes'])==81
    assert client.get('/api/models').json()['reports']['symmetric_summary.json']['n']==2970


def test_import_rolls_back_all_cards_on_corruption(tmp_path):
    root=fixture_reports(tmp_path)
    bad=sorted((root/'prospective').iterdir())[-1]/'card_predictions.csv'
    bad.write_bytes(bad.read_bytes()+b'corrupt')
    store=Database(tmp_path/'ledger.sqlite3')
    with pytest.raises(IntegrityError,match='integrity'):store.import_reports(root)
    assert store.stats()['snapshots']==0
    assert store.stats()['fighters']==0


def test_immutable_predictions_and_changed_lock_config_rejected(tmp_path):
    root=fixture_reports(tmp_path);store=Database(tmp_path/'ledger.sqlite3');store.import_reports(root)
    before=store.stats()
    with pytest.raises(sqlite3.IntegrityError,match='append-only'):
        with store.connect() as db:db.execute('UPDATE predictions SET p_home=0.8')
    with pytest.raises(sqlite3.IntegrityError,match='append-only'):
        with store.connect() as db:db.execute('DELETE FROM snapshots')
    marker=next((root/'prospective').glob('*/lock.json'))
    cfg=json.loads(marker.read_text());cfg['locked_at']='2099-01-01T00:00:00Z';marker.write_text(json.dumps(cfg))
    with pytest.raises(IntegrityError,match='Conflicting'):store.import_reports(root)
    assert store.stats()==before


def test_append_results_and_score_without_changing_prediction(tmp_path):
    root=fixture_reports(tmp_path);store=Database(tmp_path/'ledger.sqlite3');store.import_reports(root)
    key=store.locks()[0];before=store.snapshot(key)[0]
    folder=root/'prospective'/key
    reconcile=folder/'reconciliations'/'20261012T000000Z';reconcile.mkdir(parents=True)
    result=pd.DataFrame([dict(provider_event_id=before.provider_event_id.iloc[0],result='home',result_observed_at='2026-10-12T00:00:00Z',result_source_url='https://ufcstats.com/fight-details/test')])
    result.to_csv(reconcile/'verified_results.csv',index=False)
    score=dict(lock_id=key,scored_at='2026-10-12T00:00:00Z',decisive=1,pending=11)
    (folder/'20261012T000000Z_score.json').write_text(json.dumps(score))
    assert store.import_reports(root)['outcomes']==1
    assert store.latest_score(key)==score
    assert store.import_reports(root)['outcomes']==1
    pd.testing.assert_frame_equal(store.snapshot(key)[0],before)
    (folder/'20261012T000000Z_score.json').write_text(json.dumps({**score,'decisive':2}))
    with pytest.raises(IntegrityError,match='Conflicting'):store.import_reports(root)
    assert store.latest_score(key)==score


def test_missing_or_pre_event_results_rejected(tmp_path):
    root=fixture_reports(tmp_path);store=Database(tmp_path/'ledger.sqlite3');store.import_reports(root)
    key=store.locks()[0];pred=store.snapshot(key)[0]
    folder=root/'prospective'/key/'reconciliations'/'early';folder.mkdir(parents=True)
    pd.DataFrame([dict(provider_event_id=pred.provider_event_id.iloc[0],result='home',result_observed_at='2026-10-10T00:00:00Z',result_source_url='https://ufcstats.com/fight-details/test')]).to_csv(folder/'verified_results.csv',index=False)
    with pytest.raises(IntegrityError,match='completion'):store.import_reports(root)
    assert store.stats()['outcomes']==0
