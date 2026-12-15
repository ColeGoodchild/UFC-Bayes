import json
import math
import pytest
from ufc_predictor.evaluation.expected_value import (
    expected_value, to_decimal_odds, fair_model_value, card_expected_values,
)


@pytest.mark.parametrize('p,odds,fmt,expected', [
    (.7, -200, 'american', 5),       # favorite, $50 profit on $100
    (.6, 1.5, 'decimal', -10),
    (.4, 200, 'american', 20),       # underdog, $200 profit on $100
    (.2, 3, 'decimal', -40),
    (.5, 100, 'american', 0),
    (.5, -100, 'american', 0),
    (.5, 2, 'decimal', 0),
    (.7, 2/3, 'implied_probability', 5),
    (0, 2, 'decimal', -100),
    (1, 2, 'decimal', 100),
])
def test_standard_formula_favorites_underdogs_even_money_and_boundaries(p, odds, fmt, expected):
    assert expected_value(p, odds, 100, fmt) == pytest.approx(expected)


@pytest.mark.parametrize('p', [None, float('nan'), float('inf'), -.01, 1.01, True, '0.6'])
def test_invalid_probabilities_are_unavailable(p):
    assert expected_value(p, 2, 100) is None


@pytest.mark.parametrize('odds,fmt', [
    (None, 'decimal'), (float('nan'), 'decimal'), (float('inf'), 'decimal'),
    (0, 'decimal'), (1, 'decimal'), (-2, 'decimal'), (True, 'decimal'),
    (0, 'american'), (50, 'american'), (-50, 'american'),
    (0, 'implied_probability'), (1, 'implied_probability'),
    (5e-324, 'implied_probability'), (2, 'unknown'),
])
def test_invalid_or_unbounded_odds_are_unavailable(odds, fmt):
    assert expected_value(.5, odds, 100, fmt) is None
    assert to_decimal_odds(odds, fmt) is None


@pytest.mark.parametrize('stake', [None, 0, -100, float('nan'), float('inf'), True])
def test_invalid_stake(stake):
    assert expected_value(.6, 2, stake) is None


def test_stake_scaling_fair_odds_precision_and_overflow():
    assert expected_value(.6, 2, 250) == pytest.approx(2.5 * expected_value(.6, 2, 100))
    for p in [.01, .4, .5, .8319110525525465, .99]:
        value = fair_model_value(p, 100)
        assert value['decimal_odds'] == 1/p
        assert value['ev_dollars'] == 0 and math.copysign(1, value['ev_dollars']) == 1
    for p in [0, 1]:
        assert fair_model_value(p, 100)['ev_dollars'] is None
        assert fair_model_value(p, 100)['unavailable_reason']
    assert expected_value(1, 1e308, 1e308) is None


def inputs():
    fights = [dict(provider_event_id='fight', fighter_home='Home', fighter_away='Away',
                   p_home=.7, p_away=.3, market_p_home_median=.9)]
    quotes = [dict(provider_event_id='fight',bookmaker='draftkings',
                   decimal_odds_home=1.8,decimal_odds_away=2.,market_p_home=10/19),
              dict(provider_event_id='fight',bookmaker='fanduel',
                   decimal_odds_home=2.05,decimal_odds_away=1.85,market_p_home=1.85/3.9)]
    comparison = dict(fights=[dict(provider_event_id='fight',p_neural_home=.4,p_neural_away=.6)])
    return fights, quotes, comparison


def test_four_way_sources_never_mix_and_book_probabilities_are_not_the_board_median():
    fights, quotes, comparison = inputs()
    result = card_expected_values(fights, quotes, comparison, 100)
    assert result['stake'] == 100 and result['default_bookmaker'] == 'draftkings'
    row = result['fights'][0]
    assert row['models']['logistic']['home']['probability'] == .7
    assert row['models']['neural']['home']['probability'] == .4
    assert row['models']['logistic']['home']['decimal_odds'] == pytest.approx(1/.7)
    assert row['models']['neural']['home']['decimal_odds'] == 2.5
    for model in row['models'].values():
        assert model['home']['ev_dollars'] == 0 and model['away']['ev_dollars'] == 0
    market = row['markets'][0]
    assert market['home']['probability'] == 10/19
    assert market['away']['probability'] == pytest.approx(9/19)
    assert market['home']['ev_dollars'] == pytest.approx(-100/19)
    assert market['home']['ev_dollars'] != expected_value(.7,1.8,100)
    assert market['home']['ev_dollars'] != expected_value(.9,1.8,100)
    assert row['markets'][1]['home']['ev_dollars'] != market['home']['ev_dollars']
    json.dumps(result, allow_nan=False)


def test_missing_line_missing_model_and_one_sided_missing_price():
    fights, quotes, comparison = inputs()
    result = card_expected_values(fights, [], {}, 100)['fights'][0]
    assert result['markets'] == []
    assert result['models']['logistic']['home']['ev_dollars'] == 0
    assert result['models']['neural']['home']['ev_dollars'] is None
    quotes[0]['decimal_odds_home'] = None
    result = card_expected_values(fights,quotes[:1],comparison,100)['fights'][0]
    assert result['markets'][0]['home']['ev_dollars'] is None
    assert result['markets'][0]['away']['ev_dollars'] == pytest.approx(-100/19)
    quotes[0]['market_p_home'] = float('nan')
    result = card_expected_values(fights,quotes[:1],comparison,100)
    assert all(result['fights'][0]['markets'][0][side]['ev_dollars'] is None for side in ['home','away'])
    json.dumps(result, allow_nan=False)
