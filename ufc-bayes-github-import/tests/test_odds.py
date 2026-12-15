import importlib.util
from pathlib import Path
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('backtest',Path(__file__).parents[1]/'scripts/backtest_odds.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def example():
    odds=pd.DataFrame([dict(fight_id='f',bookmaker='book',odds_timestamp='2025-01-01T12:00:00Z',decision_timestamp='2025-01-01T13:00:00Z',decimal_odds_a=2.,decimal_odds_b=2.)])
    pred=pd.DataFrame([dict(fight_id='f',event_id='e',event_date='2025-01-02',target=1,p_a=.6)])
    return odds,pred


def test_ev_and_flat_profit():
    o,p=example();j=m.validate_and_join(o,p);b,s=m.simulate(j)
    assert j.market_p_a.iloc[0]==.5
    assert abs(j.ev_a.iloc[0]-.2)<1e-9
    assert len(b)==1 and s['net_units']==1


def test_future_odds_rejected():
    o,p=example();o['odds_timestamp']='2025-01-01T14:00:00Z'
    with pytest.raises(ValueError,match='after decision'):m.validate_and_join(o,p)


def test_same_day_cutoff_rejected():
    o,p=example();o['decision_timestamp']='2025-01-02T01:00:00Z'
    with pytest.raises(ValueError,match='Decision must'):m.validate_and_join(o,p)


def test_unknown_id_rejected():
    o,p=example();o['fight_id']='wrong'
    with pytest.raises(ValueError,match='Unknown fight'):m.validate_and_join(o,p)
