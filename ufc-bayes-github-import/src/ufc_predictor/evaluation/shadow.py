"""Paired prospective probability scoring, isolated from the paper-return ledger."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd

OUTCOME_COLUMNS = ['provider_event_id', 'fighter_home_id', 'fighter_away_id',
                   'result', 'result_observed_at', 'result_source_url']


def checked_json(path):
    path = Path(path)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != path.with_suffix('.sha256').read_text().strip():
        raise ValueError(f'Integrity failure: {path.name}')
    return json.loads(raw)


def utc_time(value):
    result = pd.Timestamp(value)
    if pd.isna(result) or result.tzinfo is None:
        raise ValueError('Timestamp must include timezone')
    return result.tz_convert('UTC')


def verify_study(study):
    study = Path(study)
    protocol = checked_json(study / 'protocol.json')
    if protocol['study'] != 'baseline_shrink3_v1':
        raise ValueError('Unsupported study protocol')
    for name, digest in protocol['models'].items():
        if Path(name).name != name or hashlib.sha256((study / name).read_bytes()).hexdigest() != digest:
            raise ValueError('Frozen model integrity failure')
    return protocol


def verify_card(card):
    card = Path(card)
    protocol = verify_study(card.parent)
    manifest = checked_json(card / 'manifest.json')
    if manifest['protocol_sha256'] != hashlib.sha256((card.parent / 'protocol.json').read_bytes()).hexdigest() or manifest['models'] != protocol['models']:
        raise ValueError('Forecasts belong to a different protocol or model')
    if set(manifest['files']) != {'source_card.csv', 'paired_forecasts.csv'}:
        raise ValueError('Incomplete forecast evidence')
    for name, digest in manifest['files'].items():
        if hashlib.sha256((card / name).read_bytes()).hexdigest() != digest:
            raise ValueError('Forecast integrity failure')
    pred = pd.read_csv(card / 'paired_forecasts.csv')
    source = pd.read_csv(card / 'source_card.csv')
    if pred.empty or len(pred) != manifest['n'] or pred.provider_event_id.duplicated().any():
        raise ValueError('Empty or duplicate forecast IDs')
    for frame in [pred, source]:
        if frame[['provider_event_id', 'fighter_home_id', 'fighter_away_id', 'ufc_event_date', 'event_name']].isna().any().any():
            raise ValueError('Missing forecast identities')
        if frame.ufc_event_date.nunique() != 1 or frame.event_name.nunique() != 1:
            raise ValueError('Expected exactly one card')
        if frame.fighter_home_id.eq(frame.fighter_away_id).any():
            raise ValueError('Fighter cannot face itself')
    cols = list(source.columns)
    if not pred[cols].equals(source):
        raise ValueError('Forecasts do not cover the complete reviewed card')
    locked = utc_time(manifest['locked_at'])
    registered = utc_time(protocol['registered_at'])
    event = pd.to_datetime(pred.ufc_event_date, utc=True).min()
    if not registered <= locked < event or not pred.locked_at.map(utc_time).eq(locked).all():
        raise ValueError('Registration/forecast times violate pre-event lock')
    if pd.Timestamp(manifest['history_max_date']).date() >= event.date():
        raise ValueError('History reaches event day')
    for col in ['baseline_p_home', 'shrink3_p_home']:
        if not np.isfinite(pred[col]).all() or not pred[col].between(0, 1).all():
            raise ValueError('Invalid forecast probabilities')
    return pred, manifest


def result_cutoff(pred):
    cutoff = pd.to_datetime(pred.ufc_event_date, utc=True).max() + pd.Timedelta(days=1)
    if 'provider_commence_time' in pred:
        cutoff = max(cutoff, pd.to_datetime(pred.provider_commence_time, utc=True).max())
    return cutoff


def score_card(card, results, now=None):
    now = utc_time(now or datetime.now(timezone.utc))
    pred, manifest = verify_card(card)
    if now < result_cutoff(pred):
        raise ValueError('Event outcome window has not opened')
    if not set(OUTCOME_COLUMNS).issubset(results):
        raise ValueError('Missing outcome identity or provenance columns')
    results = results[OUTCOME_COLUMNS].copy()
    if results.isna().any().any() or results.provider_event_id.duplicated().any():
        raise ValueError('Incomplete or duplicate outcomes')
    if not set(results.provider_event_id).issubset(pred.provider_event_id):
        raise ValueError('Unknown outcome IDs')
    if not results.result.isin(['home', 'away', 'draw', 'no_contest', 'cancelled']).all():
        raise ValueError('Invalid outcome')
    if len(results):
        observed = results.result_observed_at.map(utc_time)
        if ((observed < result_cutoff(pred)) | (observed > now)).any():
            raise ValueError('Outcome observation outside post-event window')
        identities = results.merge(pred[['provider_event_id', 'fighter_home_id', 'fighter_away_id']], on='provider_event_id', suffixes=('', '_locked'), validate='one_to_one')
        for side in ['home', 'away']:
            if not identities[f'fighter_{side}_id'].eq(identities[f'fighter_{side}_id_locked']).all():
                raise ValueError('Outcome fighter identities do not match forecast')
        for row in results.to_dict('records'):
            url = urlparse(row['result_source_url'])
            valid = url.scheme in ['http', 'https'] and url.hostname == 'ufcstats.com' and url.path.startswith('/fight-details/') and len(url.path.removeprefix('/fight-details/')) > 0
            if row['result'] == 'cancelled':
                valid |= url.scheme == 'https' and url.hostname in ['ufc.com', 'www.ufc.com'] and url.path.startswith('/news/')
            if not valid:
                raise ValueError('Expected UFCStats result source or official UFC cancellation notice')
    rows = pred.merge(results[['provider_event_id', 'result', 'result_observed_at', 'result_source_url']], on='provider_event_id', how='left', validate='one_to_one')
    rows['status'] = np.where(rows.result.isna(), 'pending', np.where(rows.result.isin(['home', 'away']), 'decisive', 'excluded'))
    rows['target'] = np.where(rows.status.eq('decisive'), rows.result.eq('home').astype(float), np.nan)
    for model in ['baseline', 'shrink3']:
        probability = rows[model + '_p_home'].clip(1e-15, 1 - 1e-15)
        rows[model + '_log_loss'] = -(rows.target * np.log(probability) + (1 - rows.target) * np.log(1 - probability))
        rows[model + '_brier'] = (rows[model + '_p_home'] - rows.target) ** 2
        rows[model + '_correct'] = np.where(rows.status.eq('decisive'), (rows[model + '_p_home'] >= .5).eq(rows.target), np.nan)
    rows['log_loss_gain'] = rows.baseline_log_loss - rows.shrink3_log_loss
    return rows, dict(scored_at=now.isoformat(), card=Path(card).name, forecast_manifest_sha256=hashlib.sha256((Path(card) / 'manifest.json').read_bytes()).hexdigest(), decisive=int(rows.status.eq('decisive').sum()), pending=int(rows.status.eq('pending').sum()), excluded=int(rows.status.eq('excluded').sum()))


def save_score(card, results, now=None):
    """Append complete outcome snapshots; require earlier outcomes to be retained."""
    card = Path(card)
    rows, summary = score_card(card, results, now)
    previous = sorted((card / 'scores').glob('*/summary.json'))
    if previous:
        earlier, old = load_score(card, previous[-1].parent)
        old_results = earlier[earlier.result.notna()][OUTCOME_COLUMNS].set_index('provider_event_id')
        new_results = results[OUTCOME_COLUMNS].set_index('provider_event_id')
        if not set(old_results.index).issubset(new_results.index):
            raise ValueError('New snapshot drops previously recorded outcomes')
        if not new_results.loc[old_results.index, ['fighter_home_id', 'fighter_away_id', 'result']].equals(old_results[['fighter_home_id', 'fighter_away_id', 'result']]):
            raise ValueError('Conflicting outcome; retain original and review correction separately')
        if utc_time(summary['scored_at']) <= utc_time(old['scored_at']):
            raise ValueError('Score snapshots must be chronological')
    stamp = utc_time(summary['scored_at']).strftime('%Y%m%dT%H%M%S%fZ')
    dest = card / 'scores' / stamp
    dest.mkdir(parents=True, exist_ok=False)
    results[OUTCOME_COLUMNS].to_csv(dest / 'outcomes.csv', index=False)
    rows.to_csv(dest / 'paired_scores.csv', index=False)
    summary['files'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.glob('*.csv')}
    raw = json.dumps(summary, sort_keys=True, indent=2).encode()
    (dest / 'summary.json').write_bytes(raw)
    (dest / 'summary.sha256').write_text(hashlib.sha256(raw).hexdigest() + '\n')
    return dest


def load_score(card, folder):
    folder = Path(folder)
    summary = checked_json(folder / 'summary.json')
    if set(summary['files']) != {'outcomes.csv', 'paired_scores.csv'}:
        raise ValueError('Incomplete scoring evidence')
    for name, digest in summary['files'].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError('Score evidence integrity failure')
    outcomes = pd.read_csv(folder / 'outcomes.csv')
    rows, recomputed = score_card(card, outcomes, now=summary['scored_at'])
    for key, value in recomputed.items():
        if summary[key] != value:
            raise ValueError('Score does not match retained outcome evidence')
    stored = pd.read_csv(folder / 'paired_scores.csv')
    pd.testing.assert_frame_equal(rows, stored, check_dtype=False, atol=1e-12, rtol=1e-12)
    return rows, summary


def cohort_report(study):
    study = Path(study)
    verify_study(study)
    cards = []
    for marker in study.glob('*/manifest.json'):
        pred, manifest = verify_card(marker.parent)
        cards.append((str(pred.ufc_event_date.iloc[0]), str(pred.event_name.iloc[0]), marker.parent, pred))
    cards.sort(key=lambda item: (item[0], item[1]))
    if len({(c[0], c[1]) for c in cards}) != len(cards):
        raise ValueError('Duplicate card in study')
    ids = [fight for _, _, _, pred in cards for fight in pred.provider_event_id]
    if len(ids) != len(set(ids)):
        raise ValueError('Fight enrolled more than once')
    primary = cards[:30]
    decisive, pending, excluded, reconciled = [], 0, 0, 0
    for date, name, card, pred in primary:
        scores = sorted((card / 'scores').glob('*/summary.json'))
        if not scores:
            pending += len(pred)
            continue
        rows, summary = load_score(card, scores[-1].parent)
        pending += summary['pending']; excluded += summary['excluded']
        reconciled += int(summary['pending'] == 0)
        selected = rows[rows.status.eq('decisive')].copy()
        selected['cluster'] = date + ':' + name
        decisive.append(selected)
    data = pd.concat(decisive, ignore_index=True) if decisive else pd.DataFrame()
    ready = len(primary) == 30 and reconciled == 30 and len(data) >= 100
    metrics = None
    gain = None
    if len(data):
        metrics = {model: {metric: float(data[model + '_' + metric].mean()) for metric in ['log_loss', 'brier', 'correct']} for model in ['baseline', 'shrink3']}
        for model in metrics:
            metrics[model]['accuracy'] = metrics[model].pop('correct')
        gain = float(data.log_loss_gain.mean())
    interval = None
    if ready:
        # Include zero-decisive cards as clusters in the fixed horizon.
        totals = pd.DataFrame({'cluster': [d + ':' + n for d, n, _, _ in primary]}).set_index('cluster')
        observed = data.groupby('cluster').agg(n=('log_loss_gain', 'size'), gain=('log_loss_gain', 'sum'))
        values = totals.join(observed).fillna(0).to_numpy()
        sums = values[np.random.default_rng(42).integers(0, 30, size=(10000, 30))].sum(axis=1)
        valid = sums[:, 0] > 0
        if not valid.all():
            raise ValueError('Degenerate event bootstrap; primary review requires statistical review')
        interval = np.quantile(sums[:, 1] / sums[:, 0], [.025, .975]).tolist()
    return dict(study='baseline_shrink3_v1', registered_cards=len(cards), primary_cards=len(primary), horizon_cards=30,
                reconciled_cards=reconciled, paired_decisive=len(data), minimum_paired=100,
                pending=pending, excluded=excluded, cards_outside_primary=max(0, len(cards) - 30),
                review_status='primary_horizon_complete' if ready else 'incomplete',
                metrics=metrics, mean_log_loss_gain=gain, primary_gain_95ci=interval,
                predictive_improvement_criterion_met=bool(ready and gain > 0 and interval[0] > 0),
                demonstrated_positive_return=False, cloud_productization_gate='paused',
                notes=['Interim metrics are descriptive; primary interval withheld until the fixed horizon reconciles.',
                       'Source URLs are provenance, not independently authenticated results.',
                       'Probability improvement does not establish betting return or authorize model promotion.'])
