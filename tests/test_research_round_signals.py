import numpy as np,pandas as pd
from ufc_predictor.features.research_round_signals import add_research_round_signals

def test_research_history_defers_same_day_and_uses_only_prior_outcomes():
    f=pd.DataFrame([dict(fight_id=str(i),event_date=day,fighter_a_id='a',fighter_b_id='b',winner='A',method='KO/TKO',scheduled_rounds=5) for i,day in enumerate(['2020-01-01','2020-02-01','2020-02-01','2020-03-01'])]);r=[]
    for i in range(4):
        for fighter in ['a','b']:
            for round_number in [1,4]:r.append(dict(fight_id=str(i),fighter_id=fighter,round=round_number,round_seconds=300,knockdowns=int(fighter=='a' and round_number==1),sig_str_landed=10 if round_number==1 else 12 if fighter=='a' else 8,sig_str_attempted=20 if round_number==1 else 40,td_landed=0,td_attempted=0,control_seconds=np.nan))
    rounds=pd.DataFrame(r);a,cols=add_research_round_signals(f[['fight_id']],f,rounds)
    assert a.loc[0,cols].eq(0).all()
    assert np.isclose(a.loc[1,'research_prior_r1_kd_finish_rate'],1/6)
    assert np.isclose(a.loc[1,'research_prior_late_sig_accuracy_change'],1/60)
    assert a.loc[1,'research_prior_late_control_fraction_change_evidence']==0
    changed=f.copy();changed.loc[changed.fight_id.isin(['1','2','3']),'winner']='B';b,_=add_research_round_signals(f[['fight_id']],changed,rounds)
    pd.testing.assert_frame_equal(a.loc[:2,cols],b.loc[:2,cols]);assert not a.loc[3,cols].equals(b.loc[3,cols])
