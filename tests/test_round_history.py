import pandas as pd
from ufc_predictor.features.round_history import add_round_features

def test_future_rounds_cannot_change_earlier_features():
    fights=pd.DataFrame([dict(fight_id=str(i),event_date=date,fighter_a_id='a',fighter_b_id='b') for i,date in enumerate(['2020-01-01','2020-02-01','2020-03-01'])])
    rows=[]
    for fid in ['0','1','2']:
        for fighter in ['a','b']:
            for rnd in [1,2,3]:rows.append(dict(fight_id=fid,fighter_id=fighter,round=rnd,round_seconds=300,sig_str_attempted=10+rnd*(fighter=='a'),sig_str_landed=5,td_attempted=0,td_landed=0,control_seconds=0))
    rounds=pd.DataFrame(rows);a,features=add_round_features(fights[['fight_id']],fights,rounds)
    rounds.loc[rounds.fight_id.eq('1'),'sig_str_attempted']=10000
    b,_=add_round_features(fights[['fight_id']],fights,rounds)
    pd.testing.assert_frame_equal(a.loc[:1,features],b.loc[:1,features])
    assert a.loc[2,features].tolist()!=b.loc[2,features].tolist()
    assert a.loc[0,features].eq(0).all()
