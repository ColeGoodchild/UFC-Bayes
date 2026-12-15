import pytest
from ufc_predictor.evaluation.readiness import probability_metrics


def test_probability_diagnostics_empty_and_calibration():
    assert probability_metrics([],[])['brier'] is None
    m=probability_metrics([.8,.2],[1,0])
    assert m['brier']==pytest.approx(.04) and m['accuracy']==1
    assert sum(b['n'] for b in m['calibration'])==2
    with pytest.raises(ValueError):probability_metrics([1.1],[1])
