import pandas as pd
import pytest
from ufc_predictor.evaluation.sensitivity import conservative_selection


def inputs():
    p=pd.DataFrame(dict(fight_id=['x'],event_id=['e'],event_date=['2020-01-01'],probability=[.6],target=[1],a_pre_observed_fights=[2],b_pre_observed_fights=[2]))
    q=pd.DataFrame(dict(fight_id=['x'],odds_a=[1.8],odds_b=[2.2]))
    return p,q


def test_stress_drops_marginal_edge_and_never_switches_side():
    p,q=inputs();base=conservative_selection(p,q);stress=conservative_selection(p,q,.02,.02)
    assert base.status.iloc[0]=='selected' and stress.status.iloc[0]=='no_positive_quoted_ev'
    assert stress.favored_side.iloc[0]=='a'
    assert stress.selected_probability.iloc[0]==pytest.approx(.58)
    assert stress.decimal_odds.iloc[0]==pytest.approx(1.784)
    p.target=0
    assert conservative_selection(p,q,.02,.02).status.equals(stress.status)


def test_invalid_haircuts_rejected():
    with pytest.raises(ValueError):conservative_selection(*inputs(),payout_haircut=1)
