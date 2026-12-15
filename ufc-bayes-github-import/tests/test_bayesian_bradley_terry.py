import numpy as np
import pandas as pd

from ufc_predictor.models.bayesian_bradley_terry import BayesianBradleyTerry


def synthetic_fights(seed=7, n=180):
    rng = np.random.default_rng(seed)
    fighters = [f"f{i}" for i in range(24)]
    ability = {fighter: rng.normal(0, 0.25) for fighter in fighters}
    rows = []
    for i in range(n):
        a, b = rng.choice(fighters, 2, replace=False)
        x = rng.normal()
        p = 1/(1+np.exp(-(ability[a]-ability[b]+0.45*x)))
        rows.append({"fighter_a_id": a, "fighter_b_id": b,
                     "diff_signal": x, "target": int(rng.random() < p)})
    return pd.DataFrame(rows)


def test_prediction_is_orientation_invariant():
    data = synthetic_fights()
    model = BayesianBradleyTerry(["diff_signal"], fighter_ability_prior_sd=0.2).fit(data)
    original = model.predict_posterior(data.iloc[:30])
    swapped = data.iloc[:30].copy()
    swapped[["fighter_a_id", "fighter_b_id"]] = swapped[["fighter_b_id", "fighter_a_id"]].to_numpy()
    swapped["diff_signal"] *= -1
    reversed_prediction = model.predict_posterior(swapped)
    assert np.allclose(original.probability_a + reversed_prediction.probability_a, 1.0, atol=1e-10)
    assert np.allclose(original.probability_a_approx_95_low,
                       1.0-reversed_prediction.probability_a_approx_95_high, atol=1e-10)


def test_unseen_fighters_receive_population_prior_uncertainty():
    data = synthetic_fights()
    model = BayesianBradleyTerry(["diff_signal"], fighter_ability_prior_sd=0.2).fit(data)
    known = data.iloc[[0]].copy()
    unknown = known.copy()
    unknown["fighter_a_id"] = "unseen_a"
    unknown["fighter_b_id"] = "unseen_b"
    known_pred = model.predict_posterior(known)
    unknown_pred = model.predict_posterior(unknown)
    assert bool(unknown_pred.fighter_a_seen.iloc[0]) is False
    assert bool(unknown_pred.fighter_b_seen.iloc[0]) is False
    assert unknown_pred.posterior_logit_sd.iloc[0] >= known_pred.posterior_logit_sd.iloc[0]


def test_invalid_nondifference_feature_is_rejected():
    try:
        BayesianBradleyTerry(["a_pre_sig_rate"])
    except ValueError as exc:
        assert "signed A-minus-B differences" in str(exc)
    else:
        raise AssertionError("Non-difference feature should be rejected")
