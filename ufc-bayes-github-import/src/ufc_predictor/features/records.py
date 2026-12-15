"""Observed UFC record features, frozen before each event date."""
from collections import defaultdict
import numpy as np
import pandas as pd

RECORD_FIELDS = ['pre_win_streak', 'pre_loss_streak', 'pre_longest_win_streak',
                 'pre_ko_wins', 'pre_submission_wins', 'pre_decision_wins',
                 'pre_ko_losses', 'pre_submission_losses', 'pre_decision_losses']


def build_record_snapshots(fights):
    f = fights.copy()
    f['event_date'] = pd.to_datetime(f.event_date).dt.normalize()
    if f.fight_id.duplicated().any():
        raise ValueError('Duplicate fight IDs')
    histories = defaultdict(list)
    rows = []
    for date, group in f.sort_values(['event_date', 'fight_id']).groupby('event_date', sort=True):
        pending = []
        for fight in group.to_dict('records'):
            if fight['winner'] not in ['A', 'B', 'draw', 'no_contest']:
                raise ValueError('Unknown result')
            if fight['fighter_a_id'] == fight['fighter_b_id']:
                raise ValueError('Fighter cannot face itself')
            for corner in ['a', 'b']:
                fighter = fight['fighter_' + corner + '_id']; history = histories[fighter]
                decisive = [entry for entry in history if entry[0] in ['W', 'L']]
                streak = 0
                if decisive:
                    for result, _ in reversed(decisive):
                        if result != decisive[-1][0]: break
                        streak += 1
                longest = run = 0
                for result, _ in decisive:
                    run = run + 1 if result == 'W' else 0
                    longest = max(longest, run)
                values = dict(pre_win_streak=streak if decisive and decisive[-1][0] == 'W' else 0,
                              pre_loss_streak=streak if decisive and decisive[-1][0] == 'L' else 0,
                              pre_longest_win_streak=longest)
                for outcome, label in [('W', 'wins'), ('L', 'losses')]:
                    for method, name in [('ko', 'ko'), ('submission', 'submission'), ('decision', 'decision')]:
                        values[f'pre_{name}_{label}'] = sum(r == outcome and m == method for r, m in decisive)
                rows.append(dict(fight_id=fight['fight_id'], fighter_id=fighter, event_date=date, **values))
                winner = fight['winner']
                result = 'D' if winner == 'draw' else 'NC' if winner == 'no_contest' else 'W' if winner == corner.upper() else 'L'
                raw_method = str(fight.get('method', '')).lower()
                method = 'ko' if raw_method in ['ko/tko', 'tko', 'ko'] else 'submission' if raw_method == 'submission' else 'decision' if 'decision' in raw_method else 'other'
                pending.append((fighter, (result, method)))
        for fighter, entry in pending:
            histories[fighter].append(entry)
    return pd.DataFrame(rows)


def add_record_differences(data, snapshots):
    out = data.copy()
    for side in ['a', 'b']:
        profile = snapshots[['fight_id', 'fighter_id'] + RECORD_FIELDS].rename(columns={
            'fighter_id': f'fighter_{side}_id', **{field: side + '_' + field for field in RECORD_FIELDS}})
        out = out.merge(profile, on=['fight_id', f'fighter_{side}_id'], how='left', validate='one_to_one')
    if out[['a_' + f for f in RECORD_FIELDS] + ['b_' + f for f in RECORD_FIELDS]].isna().any().any():
        raise ValueError('Incomplete record feature coverage')
    for field in RECORD_FIELDS:
        out['diff_' + field] = out['a_' + field] - out['b_' + field]
    return out

PERCENTAGE_FIELDS = {
    'pre_ko_win_rate': ('pre_ko_wins', 'pre_decisive_fights'),
    'pre_submission_win_rate': ('pre_submission_wins', 'pre_decisive_fights'),
    'pre_ko_win_share': ('pre_ko_wins', 'pre_wins'),
    'pre_submission_win_share': ('pre_submission_wins', 'pre_wins'),
    'pre_ko_loss_rate': ('pre_ko_losses', 'pre_decisive_fights'),
    'pre_submission_loss_rate': ('pre_submission_losses', 'pre_decisive_fights'),
}


def add_record_percentages(data):
    """Rates are fractions, not percentage points; zero denominator stays missing."""
    out = data.copy()
    for field, (numerator, denominator) in PERCENTAGE_FIELDS.items():
        for side in ['a', 'b']:
            n = out[side + '_' + numerator].astype(float)
            d = out[side + '_' + denominator].astype(float)
            if ((n < 0) | (d < 0) | (n > d)).any():
                raise ValueError('Invalid pre-event record counts')
            out[side + '_' + field] = n / d.where(d > 0)
        out['diff_' + field] = out['a_' + field] - out['b_' + field]
    return out
