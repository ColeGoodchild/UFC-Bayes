#!/usr/bin/env python3
"""Compare a completed-round particle posterior with supplied two-way decimal odds."""
import argparse, json
from pathlib import Path
from ufc_predictor.markets.mispricing import evaluate_market

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--input', required=True, help='Particle posterior JSON with p_a/lower_a/upper_a and odds_a/odds_b')
p.add_argument('--max-quote-age-seconds', type=float)
p.add_argument('--quote-age-seconds', type=float)
p.add_argument('--output')
a = p.parse_args()
r = json.loads(Path(a.input).read_text())
if 'odds_a' not in r or 'odds_b' not in r:
    p.error('input must include both odds_a and odds_b')
result = evaluate_market(float(r['p_a']), float(r['lower_a']), float(r['odds_a']), float(r['odds_b']),
                         upper_a=float(r['upper_a']), max_quote_age_seconds=a.max_quote_age_seconds,
                         quote_age_seconds=a.quote_age_seconds)
out = {'fight_id': r.get('fight_id'), 'round_number': r.get('round_number'),
       'as_of': r.get('as_of', r.get('created_at')), 'market_analysis': result,
       'paper_candidate': bool(result['candidate_a'] or result['candidate_b']),
       'research_only': True,
       'note': 'A candidate is a research flag only. This script does not create a ledger entry, place a wager, or validate probability calibration.'}
text = json.dumps(out, indent=2)
if a.output:
    Path(a.output).write_text(text + '\n')
print(text)
