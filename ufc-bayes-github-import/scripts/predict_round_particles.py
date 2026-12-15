#!/usr/bin/env python3
"""Generate a paper-only particle posterior from one completed-round snapshot."""
import argparse, hashlib, json
from pathlib import Path
import joblib
from ufc_predictor.live.particle_filter import RoundStateParticleFilter

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--model', default='models/bayesian_round_state_calibrated.joblib')
p.add_argument('--input', required=True, help='JSON with round_number, prior_probability_a, and all state features')
p.add_argument('--particles', type=int, default=20000)
p.add_argument('--seed', type=int, default=17)
p.add_argument('--prior-logit-sd', type=float, default=0.12)
p.add_argument('--output')
a = p.parse_args()
model_path = Path(a.model)
artifact = joblib.load(model_path)
r = json.loads(Path(a.input).read_text())
round_number = int(r['round_number'])
updater = artifact['round_updaters'].get(round_number)
if updater is None:
    raise SystemExit(f'No trained updater for round {round_number}; available: {sorted(artifact["round_updaters"])}')
features = {k: r[k] for k in artifact['state_features']}
filter_ = RoundStateParticleFilter(updater, a.particles, a.prior_logit_sd, a.seed)
result = filter_.update(features, float(r['prior_probability_a']), round_number).as_dict()
result.update({
    'fight_id': r.get('fight_id'),
    'event_id': r.get('event_id'),
    'fighter_a': r.get('fighter_a'),
    'fighter_b': r.get('fighter_b'),
    'prior_probability_a': float(r['prior_probability_a']),
    'model_version': 'bayesian_round_state_particle_v1',
    'model_sha256': hashlib.sha256(model_path.read_bytes()).hexdigest(),
    'limitations': 'One completed-round cumulative snapshot only. Recompute each later round from the frozen pre-fight prior; do not chain these cumulative snapshots as independent evidence. No in-round event resolution.'
})
for key in ('created_at', 'event_start', 'model_version', 'entry_book', 'odds_a', 'odds_b'):
    if key in r:
        result[key] = r[key]
result['p_a'] = result['probability_a']
result['lower_a'] = result['lower_a']
result['upper_a'] = result['upper_a']
out = json.dumps(result, indent=2)
if a.output:
    Path(a.output).write_text(out + '\n')
print(out)
