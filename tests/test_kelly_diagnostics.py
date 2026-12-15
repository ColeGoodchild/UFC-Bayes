import importlib.util
from pathlib import Path
import pandas as pd
import pytest


def test_weighted_calibration_and_cash_are_distinct():
    spec=importlib.util.spec_from_file_location('exposure',Path(__file__).parents[1]/'scripts/diagnose_kelly_exposure.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    rows=pd.DataFrame(dict(favored_probability=[.8,.6],won=[True,False],stake_dollars=[10,20],market_probability=[.7,.4],decimal_odds=[2,2],net_profit_dollars=[10,-20]))
    s=module.summarize(rows)
    assert s['mean_probability']==pytest.approx(.7) and s['win_rate']==.5
    assert s['stake_weighted_overprediction_pp']==pytest.approx(100/3)
    assert s['profit']==-10 and s['roi']==pytest.approx(-1/3)
    assert s['predicted_profit']==pytest.approx(10)
