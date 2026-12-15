import importlib.util
from pathlib import Path
import pandas as pd
from fastapi.testclient import TestClient
from ufc_predictor.api.app import create_app
ROOT=Path(__file__).parents[1]
spec=importlib.util.spec_from_file_location('refresh',ROOT/'scripts/refresh_dashboard.py');refresh=importlib.util.module_from_spec(spec);spec.loader.exec_module(refresh)

def test_official_card_parser_and_timezone():
    card=refresh.parse_card((ROOT/'data/external/cards/2026-10-17.html').read_text(),'https://www.ufc.com/event/ufc-fight-night-october-17-2026')
    assert card['event_date']=='2026-10-17' and len(card['rows'])==13
    assert card['rows'][0]['fighter_home']=='Joaquin Buckley'
    assert card['rows'][0]['scheduled_rounds']==5
    assert refresh.norm('Cristian Pérez')==refresh.norm('Cristian Perez')

def test_next_card_missing_odds_and_rookies(tmp_path):
    client=TestClient(create_app(ROOT/'reports',tmp_path/'dashboard.sqlite3'))
    cards=client.get('/api/cards').json()['cards'];card=[c for c in cards if c['event_date']=='2026-10-17' and c['model']=='audited_research_baseline_raw.joblib'][0]
    key=card['card_id'];data=client.get('/api/cards/'+key).json();f=data['fights']
    assert len(f)==13 and data['status']=='audited_research_candidate_not_promoted'
    assert all(abs(x['p_home']+x['p_away']-1)<1e-10 for x in f)
    assert sum(x['market_p_home_median'] is None for x in f)==2
    both_new=[x for x in f if x['fighter_home']=='Javad Mahjoub'][0]
    assert both_new['p_home']==.5 and both_new['odds_age_hours'] is None
    profiles=client.get('/api/cards/'+key+'/profiles').json()['fights']
    assert len(profiles)==13
    assert any(x['home']['label']=='Rookie' for x in profiles)
    assert client.get('/api/audited-evaluation').status_code==200
    assert client.get('/api/cards/'+key+'/evaluation').json()['status']=='awaiting_results'
    assert client.get('/api/cards/'+key+'/price-review').json()['status']=='unavailable'


def test_promoted_main_model_and_preserved_prior_snapshot(tmp_path):
    client=TestClient(create_app(ROOT/'reports',tmp_path/'dashboard.sqlite3'))
    active=client.get('/api/active-model').json();assert active['model_name']=='pooled_breakdown_logistic' and active['feature_count']==57
    cards=client.get('/api/cards').json()['cards'];new=[c for c in cards if c['model']=='pooled_breakdown_logistic'];assert new
    old=[c for c in cards if c['event_date']=='2026-10-17' and c['model']=='audited_research_baseline_raw.joblib'];assert old
    card=client.get('/api/cards/'+new[0]['card_id']).json();assert len(card['fights'])==13 and card['status']=='dashboard_main_research'
    assert all(abs(f['p_home']+f['p_away']-1)<1e-10 for f in card['fights'])
