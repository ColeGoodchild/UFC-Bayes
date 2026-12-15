import pytest
from ufc_predictor.markets.mispricing import evaluate_market

def test_no_vig_and_conservative_ev():
    x=evaluate_market(.55,.50,2.0,1.8,upper_a=.60)
    assert x['market_fair_a'] == pytest.approx((1/2)/((1/2)+(1/1.8)))
    assert x['ev_a']==pytest.approx(.10)
    assert x['ev_a_lower']==pytest.approx(0)
    assert x['ev_b_lower']==pytest.approx((1-.60)*1.8-1)
    assert not x['candidate_a']

def test_stale_quote_rejected():
    with pytest.raises(ValueError): evaluate_market(.6,.55,2,2,upper_a=.65,max_quote_age_seconds=30,quote_age_seconds=31)
