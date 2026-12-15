"""Lock paired pre-event forecasts for the registered shadow study."""
import hashlib, json
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
from ufc_predictor.config import PROCESSED_DIR, REPORT_DIR
from ufc_predictor.features.asof import build_snapshots, STAT_KEYS


def main():
    study = REPORT_DIR / 'shadow_evaluation' / 'baseline_shrink3_v1'
    raw = (study / 'protocol.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != (study / 'protocol.sha256').read_text().strip():
        raise ValueError('Protocol integrity failure')
    protocol = json.loads(raw)
    for name, digest in protocol['models'].items():
        if hashlib.sha256((study / name).read_bytes()).hexdigest() != digest:
            raise ValueError('Frozen model integrity failure')
    card = pd.read_csv(REPORT_DIR / 'verified_upcoming_card.csv')
    dates = pd.to_datetime(card.ufc_event_date)
    now = datetime.now(timezone.utc)
    # Conservative: lock before the event's UTC calendar day begins.
    if dates.min().date() <= now.date() or dates.nunique() != 1 or card.provider_event_id.duplicated().any():
        raise ValueError('Requires a unique future single-date card')
    dest = study / dates.iloc[0].strftime('%Y-%m-%d')
    if dest.exists():
        raise ValueError('Card already locked; never replace earlier forecasts')
    f = pd.read_parquet(PROCESSED_DIR / 'fights.parquet')
    f = f[pd.to_datetime(f.event_date) < dates.min()]
    s = pd.read_parquet(PROCESSED_DIR / 'fight_stats.parquet')
    s = s[s.fight_id.isin(f.fight_id)]
    dob = pd.to_datetime(pd.read_parquet(PROCESSED_DIR / 'fighter_attributes.parquet').set_index('fighter_id').dob, errors='coerce')
    pending, empty = [], []
    for row in card.to_dict('records'):
        fid = 'shadow_' + row['provider_event_id']
        pending.append(dict(fight_id=fid, event_date=row['ufc_event_date'], fighter_a_id=row['fighter_home_id'], fighter_b_id=row['fighter_away_id'], winner='no_contest', method=None, duration_seconds=np.nan))
        for fighter in [row['fighter_home_id'], row['fighter_away_id']]:
            empty.append(dict(fight_id=fid, fighter_id=fighter, **{k: np.nan for k in STAT_KEYS}))
    history = build_snapshots(pd.concat([f, pd.DataFrame(pending)], ignore_index=True), pd.concat([s, pd.DataFrame(empty)], ignore_index=True))
    baseline = joblib.load(study / 'symmetric_age_logistic.joblib')
    challenger = joblib.load(study / 'shrink3.joblib')
    rows = []
    for row in card.to_dict('records'):
        h = history[history.fight_id == 'shadow_' + row['provider_event_id']].set_index('fighter_id')
        a, b = h.loc[row['fighter_home_id']], h.loc[row['fighter_away_id']]
        values = {side + '_' + key: profile[key] for side, profile in [('a', a), ('b', b)] for key in profile.index if key.startswith('pre_')}
        values.update({key: a[key[5:]] - b[key[5:]] for key in challenger['features'] if key.startswith('diff_pre_')})
        date = pd.Timestamp(row['ufc_event_date'])
        values['diff_age'] = ((date - dob[row['fighter_home_id']]).days - (date - dob[row['fighter_away_id']]).days) / 365.2425
        x = pd.DataFrame([values])
        p = float(baseline['model'].predict_proba(x[baseline['feature_columns']])[0, 1])
        q = float(challenger['candidate'].probability(challenger['transform'].transform(x))[0])
        rows.append(dict(**row, locked_at=now.isoformat(), baseline_p_home=p, shrink3_p_home=q))
    dest.mkdir()
    card.to_csv(dest / 'source_card.csv', index=False)
    pd.DataFrame(rows).to_csv(dest / 'paired_forecasts.csv', index=False)
    sources = [PROCESSED_DIR / name for name in ['fights.parquet', 'fight_stats.parquet', 'fighter_attributes.parquet']]
    manifest = dict(locked_at=now.isoformat(), protocol_sha256=hashlib.sha256(raw).hexdigest(), models=protocol['models'], history_max_date=str(f.event_date.max()), source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}, files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.glob('*.csv')}, n=len(rows), purpose='Probability shadow study; separate from paper-return ledger')
    payload = json.dumps(manifest, indent=2, sort_keys=True).encode()
    (dest / 'manifest.json').write_bytes(payload)
    (dest / 'manifest.sha256').write_text(hashlib.sha256(payload).hexdigest() + '\n')
    print(json.dumps({'card': str(dest), 'paired_forecasts': len(rows)}, indent=2))

if __name__ == '__main__':
    main()
