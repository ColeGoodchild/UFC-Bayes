import json
from pathlib import Path
import pandas as pd
from fastapi.testclient import TestClient
from ufc_predictor.api.app import create_app
from ufc_predictor.insights.career import career_context,validate_review

ROOT=Path(__file__).parents[1]
KEY='279586bc4ac44e117f2973c6a5c6721aa04dc6a1ed121c643982be596e263d1d'

def test_complete_current_card_context_and_frozen_predictions(tmp_path):
    client=TestClient(create_app(ROOT/'reports',tmp_path/'dashboard.sqlite3'))
    before=client.get('/api/cards/'+KEY).json()
    profiles=client.get('/api/cards/'+KEY+'/profiles').json()['fights']
    people=[r[s] for r in profiles for s in ['home','away']]
    assert len(people)==26 and sum(p['label']=='Rookie' for p in people)==10
    assert all(p['age_years'] is not None and p['height_inches'] is not None for p in people)
    assert all(p['career']['career_streak_length'] is not None for p in people)
    assert {p['fighter_name'] for p in people if p['reach_inches'] is None}=={'Javad Mahjoub','Joel Faglier'}
    assert len(client.get('/api/cards/'+KEY+'/insights').json()['fights'])==13
    assert before==client.get('/api/cards/'+KEY).json() or [x['p_home'] for x in before['fights']]==[x['p_home'] for x in client.get('/api/cards/'+KEY).json()['fights']]
    stiller=next(p['career'] for p in people if p['fighter_name']=='Mackenzie Stiller')
    assert stiller['pro_wins']==6 and stiller['pro_losses']==1
    assert stiller['career_streak_length']==3 and stiller['career_streak_outcome']=='W'
    assert len(stiller['exhibitions'])==1
    javad=next(p for p in people if p['fighter_name']=='Javad Mahjoub')
    assert javad['career']['dob']=='1991-05-26'
    assert javad['career']['competition']['valid_record_pairs']==3
    assert profiles[8]['rookie_comparison']['record_adjusted_difference'] is not None


def test_unreviewed_data_is_not_published_and_cutoff_is_strict():
    p=json.loads((ROOT/'data/external/dashboard_fighter_context.json').read_text())['profiles'][5]
    assert career_context({**p,'validation_status':'pending'},'2026-10-17') is None
    cutoff=career_context(p,'2026-08-18')
    assert all(r['event_date']<'2026-08-18' for r in cutoff['recent_bouts'])
    assert not validate_review({**p,'reach_inches':float('nan')})
    assert not validate_review({**p,'pro_wins':-1})


def test_opponent_quality_changes_record_adjusted_residual():
    p=json.loads((ROOT/'data/external/dashboard_fighter_context.json').read_text())['profiles'][5]
    def scenario(opponent_wins,opponent_losses):
        bouts=[dict(event_date='2025-01-0'+str(i),outcome='W',promotion='Regional',opponent='X',fighter_record_before={'wins':2,'losses':1,'draws':0},opponent_record_before={'wins':opponent_wins,'losses':opponent_losses,'draws':0}) for i in [1,2,3]]
        return career_context({**p,'bouts':bouts,'pro_wins':3,'pro_losses':0,'pro_draws':0,'pro_no_contests':0},'2026-10-17')['competition']['record_adjusted_performance']
    assert scenario(10,1)>scenario(1,10)
    p['bouts']=p['bouts'][:2]
    p.update(pro_wins=sum(b['outcome']=='W' for b in p['bouts']),pro_losses=sum(b['outcome']=='L' for b in p['bouts']),pro_draws=0,pro_no_contests=0)
    assert career_context(p,'2026-10-17')['competition']['record_adjusted_performance'] is None
