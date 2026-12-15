from pathlib import Path
from fastapi.testclient import TestClient
from ufc_predictor.api.app import create_app


def test_locked_card_contract():
    reports=Path(__file__).parents[1]/'reports'
    client=TestClient(create_app(reports))
    assert client.get('/health').json()['read_only'] is True
    cards=client.get('/api/cards').json()['cards']
    assert len(cards)>=1
    key=[x['card_id'] for x in cards if x['event_date']=='2026-10-10'][0]
    card=client.get('/api/cards/'+key).json()
    assert len(card['fights'])==12
    assert all(abs(f['p_home']+f['p_away']-1)<1e-8 for f in card['fights'])
    assert len(client.get('/api/cards/'+key+'/odds').json()['quotes'])==81
    assert client.get('/api/cards/'+key+'/evaluation').json()['status']=='scored'
    assert client.get('/api/cards/not-a-lock').status_code==404
    assert client.post('/api/cards').status_code==405


def test_empty_reports_return_no_cards(tmp_path):
    client=TestClient(create_app(tmp_path))
    assert client.get('/api/cards').json()=={'cards':[]}


def test_dashboard_assets_are_served():
    client=TestClient(create_app(Path(__file__).parents[1]/'reports'))
    assert 'OCTAGON' in client.get('/').text
    assert client.get('/static/app.js').status_code==200
    assert client.get('/static/style.css').status_code==200


def test_operations_status_is_local_and_has_no_request_secrets():
    client=TestClient(create_app(Path(__file__).parents[1]/'reports'))
    response=client.get('/api/operations')
    assert response.status_code==200
    data=response.json()
    assert data['scheduler_enabled'] is False
    assert data['policy']['monthly_limit']==100
    assert data['policy']['daily_limit']==4
    assert data['policy']['provider_reserve']==50
    assert 'apiKey' not in response.text and 'snapshot' not in response.text


def test_descriptive_facts_and_paper_status_do_not_modify_predictions():
    client=TestClient(create_app(Path(__file__).parents[1]/'reports'))
    key=[x['card_id'] for x in client.get('/api/cards').json()['cards'] if x['event_date']=='2026-10-10'][0]
    before=client.get('/api/cards/'+key).json()
    evidence=client.get('/api/cards/'+key+'/insights').json()
    assert len(evidence['fights'])==12 and evidence['probabilities_modified'] is False
    assert all(len(r['home']['unknown'])==3 for r in evidence['fights'])
    after=client.get('/api/cards/'+key).json()
    assert [f['p_home'] for f in before['fights']]==[f['p_home'] for f in after['fights']]
    assert client.get('/api/paper-evaluation').status_code==200
