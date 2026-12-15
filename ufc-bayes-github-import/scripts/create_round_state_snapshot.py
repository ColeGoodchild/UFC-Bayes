#!/usr/bin/env python3
"""Build a strict completed-round feature snapshot from the local append-only stream."""
import argparse, json
from pathlib import Path
from ufc_predictor.live.stream_store import LiveStreamStore
from ufc_predictor.live.round_state_adapter import build_round_state_features

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--db', default='data/live_stream/live_stream.sqlite3')
p.add_argument('--fight-id', required=True, help='Provider fight ID')
p.add_argument('--as-of', required=True, help='Timezone-aware ISO-8601 availability cutoff')
p.add_argument('--fighter-a', required=True)
p.add_argument('--fighter-b', required=True)
p.add_argument('--round', type=int, required=True)
p.add_argument('--prior-probability-a', type=float, required=True)
p.add_argument('--output', required=True)
p.add_argument('--event-id')
p.add_argument('--event-start')
p.add_argument('--model-version', default='bayesian_round_state_calibrated')
p.add_argument('--created-at', help='Local availability timestamp; defaults to --as-of')
p.add_argument('--entry-book')
p.add_argument('--odds-a', type=float)
p.add_argument('--odds-b', type=float)
a = p.parse_args()
if not 0 < a.prior_probability_a < 1:
    p.error('--prior-probability-a must be between 0 and 1')
store = LiveStreamStore(a.db)
rows = store.replay_fight(a.fight_id, a.as_of)
features = build_round_state_features(rows, a.fighter_a, a.fighter_b, a.round)
out = {
    'fight_id': a.fight_id, 'event_id': a.event_id,
    'fighter_a': a.fighter_a, 'fighter_b': a.fighter_b,
    'round_number': a.round, 'prior_probability_a': a.prior_probability_a,
    'as_of': a.as_of, 'created_at': a.created_at or a.as_of, 'event_start': a.event_start,
    'model_version': a.model_version, **features,
    'observation_count': len(rows), 'research_only': True,
    'limitations': 'Completed round-scoped aggregate data only. No second-by-second inference. Each round snapshot is independently evaluated from the frozen pre-fight prior; do not chain cumulative round snapshots.'
}
if a.entry_book is not None: out['entry_book'] = a.entry_book
if (a.odds_a is None) != (a.odds_b is None):
    p.error('provide both --odds-a and --odds-b, or neither')
if a.odds_a is not None:
    if a.odds_a <= 1 or a.odds_b <= 1: p.error('decimal odds must exceed 1')
    out.update({'odds_a': a.odds_a, 'odds_b': a.odds_b})
Path(a.output).parent.mkdir(parents=True, exist_ok=True)
Path(a.output).write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out, indent=2))
