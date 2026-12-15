import pandas as pd
from ufc_predictor.insights.facts import fighter_facts


def sample():
    return pd.DataFrame([dict(fight_id=str(i),event_date=date,fighter_a_id='x',fighter_b_id='y',winner=winner,method='KO/TKO',fight_url='http://ufcstats.com/fight-details/'+str(i)) for i,date,winner in [(1,'2020-01-01','A'),(2,'2020-02-01','A'),(3,'2020-03-01','B'),(4,'2020-04-01','B')]])


def test_facts_exclude_same_day_future_and_history_after_lock():
    x=fighter_facts(sample(),'x','2020-03-01')
    assert x['observed_bouts']==2 and x['cons']==[]
    assert '2-fight win streak' in x['pros'][0]
    assert '2 of the last 2' in x['pros'][1]
    assert len(x['streak_evidence'])==2
    assert fighter_facts(sample(),'x','2021-01-01','2020-02-01')==x


def test_unknown_fighter_is_not_an_invented_zero_career_record():
    x=fighter_facts(sample(),'unknown','2021-01-01')
    assert x['observed_bouts']==0 and x['last_observed_date'] is None
    assert x['pros']==[] and len(x['unknown'])==3


def test_losses_and_reversed_corner():
    x=fighter_facts(sample(),'x','2021-01-01')
    assert '2-fight losing streak' in x['cons'][0]
    y=fighter_facts(sample(),'y','2021-01-01')
    assert '2-fight win streak' in y['pros'][0]
