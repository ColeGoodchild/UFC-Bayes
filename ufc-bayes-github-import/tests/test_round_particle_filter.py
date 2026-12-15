import numpy as np
import pandas as pd
import pytest
from ufc_predictor.models.bayesian_round_state import BayesianRoundEvidenceUpdater
from ufc_predictor.live.particle_filter import RoundStateParticleFilter

FEATURES = ['x1', 'x2']

@pytest.fixture

def updater():
    rng = np.random.default_rng(41)
    n = 800
    prior = rng.uniform(.15, .85, n)
    target = (rng.random(n) < prior).astype(int)
    x1 = (target * 0.8) + rng.normal(0, .7, n)
    x2 = (target * 0.4) + rng.normal(0, .8, n)
    frame = pd.DataFrame({'x1': x1, 'x2': x2, 'prior_probability_a': prior, 'target': target})
    return BayesianRoundEvidenceUpdater(FEATURES).fit(frame)

def test_particle_filter_is_deterministic_and_bounded(updater):
    pf = RoundStateParticleFilter(updater, n_particles=1500, seed=9)
    features = {'x1': .5, 'x2': .2}
    a = pf.update(features, .57, 2).as_dict()
    b = pf.update(features, .57, 2).as_dict()
    assert a == b
    assert 0 <= a['lower_a'] <= a['probability_a'] <= a['upper_a'] <= 1
    assert a['particle_count'] == 1500
    assert 1 <= a['effective_sample_size'] <= 1500

def test_a_b_swap_is_symmetric(updater):
    pf = RoundStateParticleFilter(updater, n_particles=3000, seed=3)
    original = pf.update({'x1': .4, 'x2': -.1}, .63, 1)
    mirrored = pf.update({'x1': -.4, 'x2': .1}, .37, 1)
    assert mirrored.probability_a == pytest.approx(1-original.probability_a, abs=2e-4)
    assert mirrored.lower_a == pytest.approx(1-original.upper_a, abs=2e-4)
    assert mirrored.upper_a == pytest.approx(1-original.lower_a, abs=2e-4)

def test_rejects_missing_or_nonfinite_features(updater):
    pf = RoundStateParticleFilter(updater, n_particles=1000)
    with pytest.raises(ValueError, match='missing'):
        pf.update({'x1': 1}, .5, 1)
    with pytest.raises(ValueError, match='finite'):
        pf.update({'x1': np.nan, 'x2': 0}, .5, 1)
