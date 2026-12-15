import hashlib
import json
import shutil
from pathlib import Path
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from ufc_predictor.api.app import create_app
from ufc_predictor.evaluation.lock_timing import first_card_start, validate_fight_day_lock

ROOT = Path(__file__).parents[1]


def test_deadline_uses_earliest_fight_broadcast_not_main_card_or_ticket_sale():
    html = '''<div class="c-listing-ticket__time" data-timestamp="1792000000"></div>
    <div class="c-event-fight-card-broadcaster__time" data-timestamp="1792281600"></div>
    <div class="c-listing-viewing-option__time" data-timestamp="1792270800"></div>'''
    assert first_card_start(html,'2026-10-17').isoformat() == '2026-10-17T21:00:00+00:00'
    manifest = dict(official_card_sha256=hashlib.sha256(html.encode()).hexdigest(),
                    event_lock_deadline='2026-10-17T21:00:00+00:00',
                    event_lock_deadline_source_url='https://www.ufc.com/event/test')
    validate_fight_day_lock(manifest,html,'2026-10-17','2026-10-17T20:59:59+00:00')
    for late in ['2026-10-17T21:00:00+00:00','2026-10-17T23:00:00+00:00']:
        with pytest.raises(ValueError):validate_fight_day_lock(manifest,html,'2026-10-17',late)
    with pytest.raises(ValueError):validate_fight_day_lock(manifest,html+'changed','2026-10-17','2026-10-17T15:00:00+00:00')
    with pytest.raises(ValueError):first_card_start('<div></div>','2026-10-17')


def test_frozen_comparison_is_paired_and_old_forecasts_are_not_backfilled(tmp_path):
    client = TestClient(create_app(ROOT/'reports',tmp_path/'state.sqlite3'))
    marker = json.loads((ROOT/'reports/dashboard_comparison_latest.json').read_text())
    key = marker['card_id']
    card = client.get('/api/cards/'+key).json()
    data = client.get('/api/cards/'+key+'/comparison').json()
    assert len(data['fights']) == 13 and data['probability_mode'] == 'raw'
    assert pd.Timestamp(data['locked_at']) < pd.Timestamp(data['event_lock_deadline'])
    for model in data['models']:
        assert pd.Timestamp(model['train_end']) < pd.Timestamp(data['event_date'])
    indexed = {r['provider_event_id']:r for r in card['fights']}
    for r in data['fights']:
        assert r['p_logistic_home'] == pytest.approx(indexed[r['provider_event_id']]['p_home'])
        for model in ['logistic','neural']:
            assert 0 < r[f'p_{model}_home'] < 1
            assert r[f'p_{model}_home'] + r[f'p_{model}_away'] == pytest.approx(1)
    old = client.get('/api/cards/'+data['source_reference_card']+'/comparison').json()
    assert old['status'] == 'unavailable' and old['fights'] == []


def test_comparison_tampering_is_rejected(tmp_path):
    key = json.loads((ROOT/'reports/dashboard_comparison_latest.json').read_text())['card_id']
    dest = tmp_path/'reports/prospective'/key
    shutil.copytree(ROOT/'reports/prospective'/key,dest)
    client = TestClient(create_app(tmp_path/'reports',tmp_path/'db.sqlite3'))
    path = '/api/cards/'+key+'/comparison'
    assert client.get(path).status_code == 200
    data = json.loads((dest/'comparison.json').read_text())
    data['fights'][0]['p_neural_home'] = .99
    (dest/'comparison.json').write_text(json.dumps(data))
    assert client.get(path).status_code == 409


def test_official_html_hash_uses_exact_utf8_bytes_and_preserves_newlines():
    raw = '<div>Montréal — Pereira</div>\r\n<div class="c-listing-viewing-option__time" data-timestamp="1792270800"></div>\r\n'.encode('utf-8')
    manifest = dict(official_card_sha256=hashlib.sha256(raw).hexdigest(),
                    event_lock_deadline='2026-10-17T21:00:00+00:00',
                    event_lock_deadline_source_url='https://www.ufc.com/event/test')
    validate_fight_day_lock(manifest,raw,'2026-10-17','2026-10-17T15:46:00+00:00')
    with pytest.raises(ValueError):
        validate_fight_day_lock(manifest,raw.replace(b'\r\n',b'\n'),'2026-10-17','2026-10-17T15:46:00+00:00')
