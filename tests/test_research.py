import numpy as np
import pandas as pd
import pytest
from ufc_predictor.evaluation.research import SymmetricCandidate,CANDIDATES,design,event_bootstrap,metrics


@pytest.mark.parametrize('name',CANDIDATES)
def test_candidates_preserve_swap_complements(name):
    rng=np.random.default_rng(4);x=pd.DataFrame(rng.normal(size=(120,3)),columns=['x','y','z']);x.loc[:5,'x']=np.nan
    y=(x.y+x.z>0).astype(int)
    m=SymmetricCandidate(name).fit(x,y)
    assert np.max(abs(m.probability(x)+m.probability(-x)-1))<1e-12
    assert m.probability(pd.DataFrame([[0,0,0]],columns=x.columns))[0]==pytest.approx(.5)


def test_round_interactions_are_odd_and_context_is_not_a_standalone_feature():
    d=pd.DataFrame(dict(diff_age=[-2,2],diff_pre_last3_win_rate=[-.2,.2],scheduled_rounds=[5,5]))
    x=design(d,['diff_age'],'symmetric_rolling')
    assert 'scheduled_rounds' not in x
    np.testing.assert_allclose(x.iloc[0],-x.iloc[1])


def test_paired_event_bootstrap_identical_reference_has_zero_gain():
    p=pd.DataFrame(dict(event_id=['a','a','b','b'],target=[0,1,0,1],probability=[.2,.8,.3,.7]))
    r=event_bootstrap(p,p.probability,draws=100)
    assert r['log_loss_gain_vs_baseline_95ci']==[0,0]
    assert metrics(p.target,p.probability)['accuracy']==1
