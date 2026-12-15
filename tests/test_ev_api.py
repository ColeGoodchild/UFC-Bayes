import importlib
import json
from pathlib import Path
from fastapi.testclient import TestClient
import pytest
from ufc_predictor.api.app import create_app

ROOT = Path(__file__).parents[1]


def test_ev_uses_saved_prices_and_frozen_models_without_changing_them(tmp_path):
    client = TestClient(create_app(ROOT/'reports',tmp_path/'dashboard.sqlite3'))
    key = json.loads((ROOT/'reports/dashboard_comparison_latest.json').read_text())['card_id']
    before = client.get('/api/cards/'+key).json()
    comparison = client.get('/api/cards/'+key+'/comparison').json()
    response = client.get('/api/cards/'+key+'/ev')
    assert response.status_code == 200
    data = response.json()
    assert data['stake'] == 100 and len(data['fights']) == 13
    assert data['odds_format'] == 'decimal'
    raw = {r['provider_event_id']:r for r in comparison['fights']}
    for row in data['fights']:
        assert row['models']['logistic']['home']['probability'] == raw[row['provider_event_id']]['p_logistic_home']
        assert row['models']['neural']['home']['probability'] == raw[row['provider_event_id']]['p_neural_home']
        for quote in row['markets']:
            for side in ['home','away']:
                value = quote[side]
                assert value['ev_dollars'] == pytest.approx(100*(value['probability']*value['decimal_odds']-1))
    assert sum(not row['markets'] for row in data['fights']) == 2
    old = client.get('/api/cards/'+comparison['source_reference_card']+'/ev').json()
    assert all(row['models']['neural']['home']['ev_dollars'] is None for row in old['fights'])
    after = client.get('/api/cards/'+key).json()
    assert [r['p_home'] for r in before['fights']] == [r['p_home'] for r in after['fights']]
    assert client.get('/api/cards/not-a-lock/ev').status_code == 404
    assert client.post('/api/cards/'+key+'/ev').status_code == 405


def test_single_configured_stake_reaches_all_ev_sources(monkeypatch,tmp_path):
    api = importlib.import_module('ufc_predictor.api.app')
    monkeypatch.setattr(api,'DASHBOARD_EV_STAKE',250.)
    client = TestClient(create_app(ROOT/'reports',tmp_path/'state.sqlite3'))
    key = json.loads((ROOT/'reports/dashboard_comparison_latest.json').read_text())['card_id']
    data = client.get('/api/cards/'+key+'/ev').json()
    assert data['stake'] == 250
    quote = next(r['markets'][0]['home'] for r in data['fights'] if r['markets'])
    assert quote['ev_dollars'] == pytest.approx(250*(quote['probability']*quote['decimal_odds']-1))
