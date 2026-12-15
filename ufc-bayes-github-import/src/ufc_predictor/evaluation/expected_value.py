"""Pure EV calculations over saved probabilities and prices; no strategy changes.

The dashboard's market probability is the saved bookmaker-specific, margin-
normalized probability, not the board median. Pair it only with that book's
saved decimal price. Model-side EV uses the model's own fair price (1 / p), so
it is zero by construction. This is not model-probability EV at a sportsbook.
"""
import math
from numbers import Real


def finite_number(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (OverflowError, ValueError):
        return None


def probability(value):
    value = finite_number(value)
    return value if value is not None and 0 <= value <= 1 else None


def to_decimal_odds(odds, odds_format='decimal'):
    """Return an unrounded decimal payout multiplier, or None for invalid odds."""
    odds = finite_number(odds)
    if odds is None:
        return None
    if odds_format == 'decimal':
        result = odds if odds > 1 else None
    elif odds_format == 'american':
        result = 1 + odds / 100 if odds >= 100 else 1 + 100 / abs(odds) if odds <= -100 else None
    elif odds_format == 'implied_probability':
        result = 1 / odds if 0 < odds < 1 else None
    else:
        return None
    return result if result is not None and math.isfinite(result) else None


def expected_value(win_probability, odds, stake, odds_format='decimal'):
    """Net dollars: p * stake * (decimal - 1) - (1-p) * stake.

    Zero/one probabilities are valid with a finite quoted payout. A zero model
    probability has no finite fair price, handled by fair_model_value below.
    Invalid inputs return None so JSON/UI can show an unavailable placeholder.
    """
    p, decimal, stake = probability(win_probability), to_decimal_odds(odds, odds_format), finite_number(stake)
    if p is None or decimal is None or stake is None or stake <= 0:
        return None
    # Multiply p first to avoid overflowing a large payout before weighting it.
    value = (p * (decimal - 1)) * stake - (1 - p) * stake
    if not math.isfinite(value):
        return None
    return 0.0 if abs(value) <= stake * 1e-12 else value


def source_value(win_probability, odds, stake, odds_format='decimal'):
    p, decimal = probability(win_probability), to_decimal_odds(odds, odds_format)
    value = expected_value(p, decimal, stake)
    reason = ('Probability unavailable or invalid' if p is None else
              'Odds unavailable or invalid' if decimal is None else
              'Stake or payout unavailable or invalid' if value is None else None)
    return dict(probability=p, decimal_odds=decimal, ev_dollars=value, unavailable_reason=reason)


def fair_model_value(win_probability, stake):
    # Derive fair odds from the unrounded model output, never a rounded UI value.
    value = source_value(win_probability, win_probability, stake, 'implied_probability')
    if value['probability'] in (0, 1):
        value['unavailable_reason'] = 'Finite actionable fair odds unavailable at probability 0 or 1'
    return value


def card_expected_values(fights, quotes, comparison, stake):
    """Adapt the API's existing records without loading models or changing locks."""
    neural = {r['provider_event_id']: r for r in comparison.get('fights', [])}
    grouped = {}
    for quote in quotes:
        grouped.setdefault(quote['provider_event_id'], []).append(quote)
    result = []
    for fight in fights:
        key = fight['provider_event_id']
        other = neural.get(key, {})
        model_values = {}
        for model in ['logistic', 'neural']:
            model_values[model] = {
                side: fair_model_value(other.get('p_logistic_'+side, fight.get('p_'+side)) if model == 'logistic' else other.get('p_neural_'+side), stake)
                for side in ['home', 'away']
            }
        markets = []
        for quote in sorted(grouped.get(key, []), key=lambda q: q['bookmaker']):
            p_home = probability(quote.get('market_p_home'))
            # Existing paired h2h quotes have complementary normalized probabilities.
            p_away = 1 - p_home if p_home is not None else None
            markets.append(dict(bookmaker=quote['bookmaker'],
                                odds_collected_at=quote.get('odds_collected_at') if isinstance(quote.get('odds_collected_at'), str) else None,
                                market_updated_at=quote.get('market_updated_at') if isinstance(quote.get('market_updated_at'), str) else None,
                                home=source_value(p_home, quote.get('decimal_odds_home'), stake),
                                away=source_value(p_away, quote.get('decimal_odds_away'), stake)))
        result.append(dict(provider_event_id=key, fighter_home=fight['fighter_home'],
                           fighter_away=fight['fighter_away'], models=model_values, markets=markets))
    books = sorted({q['bookmaker'] for q in quotes})
    default = next((book for book in ['draftkings', 'fanduel'] if book in books), books[0] if books else None)
    return dict(stake=finite_number(stake), currency='USD', odds_format='decimal', bookmakers=books,
                default_bookmaker=default, fights=result,
                market_probability_source='Saved bookmaker-specific margin-normalized probability',
                model_odds_source='Fair decimal odds = 1 / unrounded model probability',
                note='Each EV uses its own source probability and price. Model fair-odds EV is zero by construction; market EV is shared across models. Saved quotes are not live offers.')
