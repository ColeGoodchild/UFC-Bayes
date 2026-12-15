import numpy as np
import pandas as pd
from ufc_predictor.evaluation.market_blend import MarketBlend,year_forward


def sample():
    return pd.DataFrame(dict(fight_id=[str(i) for i in range(12)],event_date=[f'{2019+i//4}-06-{i%4+1:02d}' for i in range(12)],probability=[.7,.4,.6,.3]*3,market_probability=[.6,.3,.8,.4]*3,target=[1,0,0,1]*3))


def test_symmetry_and_neutral_matchup():
    d=sample();m=MarketBlend().fit(d.probability,d.market_probability,d.target)
    assert np.allclose(m.probability(d.probability,d.market_probability)+m.probability(1-d.probability,1-d.market_probability),1,atol=1e-12)
    assert m.probability([.5],[.5])[0]==.5


def test_test_year_outcomes_do_not_change_its_forecasts():
    d=sample();first,folds=year_forward(d)
    d.loc[d.event_date.str.startswith('2020'),'target']=1-d.loc[d.event_date.str.startswith('2020'),'target']
    changed,_=year_forward(d)
    assert np.allclose(first.loc[first.year.eq(2020),'blend'],changed.loc[changed.year.eq(2020),'blend'])
    assert all(pd.Timestamp(f['train_end'])<pd.Timestamp(f['test_start']) for f in folds)
    assert set(first.year)=={2020,2021}
