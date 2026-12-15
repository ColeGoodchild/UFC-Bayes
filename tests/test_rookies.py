import json
import pandas as pd
from ufc_predictor.insights.rookies import matchup_profiles

def test_rookie_profile_uses_prior_history_and_keeps_dwcs_separate(tmp_path):
    rows=[dict(fight_id='old',fight_url='https://example.com/old',event_date='2025-01-01',fighter_a_id='a',fighter_b_id='b',winner='A',method='KO/TKO'),dict(fight_id='future',fight_url='https://example.com/future',event_date='2026-01-01',fighter_a_id='a',fighter_b_id='b',winner='B',method='Submission')]
    pd.DataFrame(rows).to_parquet(tmp_path/'fights.parquet')
    pd.DataFrame([dict(fighter_id=fid,dob='2000-01-01',height_inches=h,reach_inches=h+1) for fid,h in [('a',70),('b',72)]]).to_parquet(tmp_path/'fighter_attributes.parquet')
    (tmp_path/'dwcs_prospects.json').write_text(json.dumps({'prospects':[dict(fighter_name='Alpha',season=10,week=1)]}))
    pred=pd.DataFrame([dict(provider_event_id='p',fighter_home='Alpha',fighter_away='Beta',fighter_home_id='a',fighter_away_id='b',home_observed_fights=1,away_observed_fights=1,ufc_event_date='2025-06-01',latest_history_date='2025-01-01')])
    result=matchup_profiles(pred,tmp_path,tmp_path)[0]
    assert result['home']['label']=='Rookie'
    assert result['home']['observed_ufc_bouts']==1
    assert result['home']['decisive_streak']==1 and result['home']['streak_outcome']=='W'
    assert result['home']['ufc_finish_rate']==1
    assert result['home']['height_inches_difference']==-2
    assert result['away']['height_inches_difference']==2
    assert result['home']['dwcs']['season']==10
    assert result['away']['career'] is None
