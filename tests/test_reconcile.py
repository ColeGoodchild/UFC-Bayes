import importlib.util
from pathlib import Path
import pandas as pd
spec=importlib.util.spec_from_file_location('reconcile',Path(__file__).parents[1]/'scripts/reconcile_results.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def test_reversed_source_corner_maps_correctly_and_missing_remains_pending():
    pred=pd.DataFrame([dict(provider_event_id='p',ufc_event_date='2026-10-10',fighter_home_id='h',fighter_away_id='a'),dict(provider_event_id='missing',ufc_event_date='2026-10-10',fighter_home_id='x',fighter_away_id='y')])
    f=pd.DataFrame([dict(fight_id='f',event_date='2026-10-10',fighter_a_id='a',fighter_b_id='h',winner='A',fight_url='http://ufcstats.com/fight-details/f')])
    r,p=m.reconcile(pred,f,'2026-10-11T12:00:00Z',None)
    assert r.result.tolist()==['away']
    assert p[0]['provider_event_id']=='missing'


def test_nc_preserved():
    pred=pd.DataFrame([dict(provider_event_id='p',ufc_event_date='2026-10-10',fighter_home_id='h',fighter_away_id='a')])
    f=pd.DataFrame([dict(fight_id='f',event_date='2026-10-10',fighter_a_id='a',fighter_b_id='h',winner='no_contest',fight_url='http://ufcstats.com/fight-details/f')])
    r,_=m.reconcile(pred,f,'2026-10-11T12:00:00Z',None)
    assert r.result.tolist()==['no_contest']
