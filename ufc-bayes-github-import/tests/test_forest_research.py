import numpy as np
import pandas as pd
from ufc_predictor.evaluation.forest_research import forest_design, reverse_design, nonlinear_design, SymmetricForest


def data():
    return pd.DataFrame(dict(diff_pre_observed_fights=[-3,3,0,4,-4,2],diff_age=[-10,10,0,5,-5,2],
        a_pre_observed_fights=[1,4,2,5,1,4],b_pre_observed_fights=[4,1,2,1,5,2],
        a_age=[22,32,30,35,30,27],b_age=[32,22,30,30,35,25],
        a_pre_layoff_days=[100,200,90,300,100,90],b_pre_layoff_days=[200,100,90,100,300,80],
        scheduled_rounds=[3,3,3,5,5,3],title_bout=[False,False,False,True,True,False]))


def swapped(d):
    r=d.copy()
    for col in d:
        if col.startswith('a_'):r[col]=d['b_'+col[2:]]
        elif col.startswith('b_'):r[col]=d['a_'+col[2:]]
        elif col.startswith('diff_'):r[col]=-d[col]
    return r


def test_context_swap_does_not_negate_shared_context():
    d=data();base=['diff_pre_observed_fights','diff_age']
    x=forest_design(d,base,True)
    pd.testing.assert_frame_equal(forest_design(swapped(d),base,True),reverse_design(x))
    pd.testing.assert_frame_equal(reverse_design(reverse_design(x)),x)
    # Equal age gaps with different absolute age levels remain distinguishable.
    assert x.context_mean_age.iloc[0]==27


def test_nonlinear_inputs_are_odd_and_zero_for_identical_profiles():
    d=data();base=['diff_pre_observed_fights','diff_age']
    x=nonlinear_design(d,base)
    pd.testing.assert_frame_equal(nonlinear_design(swapped(d),base),-x)
    assert np.allclose(x.iloc[2],0)


def test_forest_complementarity_and_identical_matchup_neutrality():
    d=data();x=forest_design(d,['diff_pre_observed_fights','diff_age'],True)
    model=SymmetricForest().fit(x,[0,1,1,1,0,1])
    p=model.probability(x)
    assert np.allclose(p+model.probability(reverse_design(x)),1,atol=1e-12)
    assert np.isclose(p[2],.5,atol=1e-12,rtol=0)
    assert np.isfinite(p).all()
