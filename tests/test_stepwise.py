import numpy as np,pandas as pd
from scipy.special import expit
from ufc_predictor.evaluation.stepwise import StepwiseLogit

def test_intercept_likelihood_rank_handling_and_stepwise_paths():
    rng=np.random.default_rng(8);x=rng.normal(size=600);z=rng.normal(size=600);y=rng.binomial(1,expit(2*x))
    data=pd.DataFrame({'signal':x,'noise':z,'duplicate_signal':2*x,'constant':1.})
    m=StepwiseLogit(data,y);null=m.fit([]);rate=y.mean();ll=np.sum(y*np.log(rate)+(1-y)*np.log(1-rate))
    assert np.isclose(null['log_likelihood'],ll,atol=1e-6)
    assert np.isclose(null['aic'],-2*ll+2) and np.isclose(null['bic'],-2*ll+np.log(len(y)))
    assert len(m.names)==2 and len(m.removed)==2
    selected,paths=m.select()
    for name,r in selected.items():
        assert any(c in ['signal','duplicate_signal'] for c in r['features'])
        assert r['parameter_count']==len(r['features'])+1 and r['gradient_max']<2e-6
    forward=paths['forward'];assert all(forward[i+1]['aic']<forward[i]['aic'] for i in range(len(forward)-1))
    assert len(selected['forward_bic']['features'])<=len(selected['forward_aic']['features'])
    assert len(selected['backward_bic']['features'])<=len(selected['backward_aic']['features'])

def test_unpenalized_fit_matches_statsmodels():
    import statsmodels.api as sm
    rng=np.random.default_rng(12);x=pd.DataFrame(rng.normal(size=(400,3)),columns=['a','b','c']);y=rng.binomial(1,expit(.3+1.2*x.a-.5*x.b));m=StepwiseLogit(x,y);r=m.fit(list(range(len(m.names))))
    reference=sm.Logit(y,sm.add_constant(x)).fit(disp=False)
    assert np.isclose(r['log_likelihood'],reference.llf,atol=1e-6)
    assert np.isclose(r['aic'],reference.aic,atol=1e-6) and np.isclose(r['bic'],reference.bic,atol=1e-6)
