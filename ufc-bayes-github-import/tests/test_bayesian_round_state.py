import numpy as np
import pandas as pd
from ufc_predictor.models.bayesian_round_state import BayesianRoundEvidenceUpdater

FEATURES=["x1","x2"]
def test_round_evidence_update_is_orientation_symmetric():
    rng=np.random.default_rng(7); n=300
    x=rng.normal(size=(n,2)); prior=1/(1+np.exp(-rng.normal(size=n)))
    y=(rng.random(n)<1/(1+np.exp(-(np.log(prior/(1-prior))+0.8*x[:,0]-0.4*x[:,1])))).astype(int)
    train=pd.DataFrame({"x1":x[:,0],"x2":x[:,1],"prior_probability_a":prior,"target":y})
    model=BayesianRoundEvidenceUpdater(FEATURES).fit(train)
    original=model.predict(train.iloc[:20])
    swapped=train.iloc[:20].copy(); swapped[FEATURES]=-swapped[FEATURES]; swapped.prior_probability_a=1-swapped.prior_probability_a
    reverse=model.predict(swapped)
    assert np.allclose(original["probability_a"],1-reverse["probability_a"],atol=1e-8)
    assert np.allclose(original["log_bayes_factor"],-reverse["log_bayes_factor"],atol=1e-8)

def test_round_evidence_returns_probabilities_in_unit_interval():
    rng=np.random.default_rng(11); n=120
    x=rng.normal(size=(n,2)); p=np.clip(rng.uniform(.1,.9,n),.01,.99); y=(rng.random(n)<p).astype(int)
    frame=pd.DataFrame({"x1":x[:,0],"x2":x[:,1],"prior_probability_a":p,"target":y})
    model=BayesianRoundEvidenceUpdater(FEATURES).fit(frame)
    out=model.predict(frame)
    assert np.all((out["probability_a"]>0)&(out["probability_a"]<1))
    assert np.all((out["survival_conditioned_prior_probability_a"]>0)&(out["survival_conditioned_prior_probability_a"]<1))

def test_calibrated_prediction_preserves_orientation_symmetry():
    rng=np.random.default_rng(21); n=300
    x=rng.normal(size=(n,2)); prior=1/(1+np.exp(-rng.normal(size=n)))
    y=(rng.random(n)<1/(1+np.exp(-(np.log(prior/(1-prior))+0.7*x[:,0]-0.3*x[:,1])))).astype(int)
    train=pd.DataFrame({"x1":x[:,0],"x2":x[:,1],"prior_probability_a":prior,"target":y})
    model=BayesianRoundEvidenceUpdater(FEATURES).fit(train)
    model.calibration_slope_=1.7
    original=model.predict_calibrated(train.iloc[:25])
    swapped=train.iloc[:25].copy(); swapped[FEATURES]=-swapped[FEATURES]; swapped.prior_probability_a=1-swapped.prior_probability_a
    reverse=model.predict_calibrated(swapped)
    assert np.allclose(original["probability_a_calibrated"],1-reverse["probability_a_calibrated"],atol=1e-8)
    assert original["calibration_applied"].all()


def test_missing_calibrator_returns_raw_probability_unchanged():
    rng=np.random.default_rng(22); n=120
    x=rng.normal(size=(n,2)); p=np.clip(rng.uniform(.1,.9,n),.01,.99); y=(rng.random(n)<p).astype(int)
    frame=pd.DataFrame({"x1":x[:,0],"x2":x[:,1],"prior_probability_a":p,"target":y})
    model=BayesianRoundEvidenceUpdater(FEATURES).fit(frame)
    out=model.predict_calibrated(frame)
    assert np.allclose(out["probability_a"],out["probability_a_calibrated"])
    assert not out["calibration_applied"].any()
