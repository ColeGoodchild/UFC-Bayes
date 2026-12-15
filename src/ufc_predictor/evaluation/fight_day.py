"""Append-only fight-day reaffirmations with reviewed context and explicit unknowns."""
import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd
from .paper import verify_paper_lock


def utc(value):
    t=pd.Timestamp(value)
    if t.tzinfo is None:raise ValueError('Timezone required')
    return t.tz_convert('UTC')


def lock_context(paper_lock,context_file,output,now=None):
    now=utc(now or datetime.now(timezone.utc));raw=Path(context_file).read_bytes();context=json.loads(raw)
    start=utc(context['event_start'])
    if now>=start:raise ValueError('Event already started; refuse pre-event lock')
    if utc(context['reviewed_at'])>now:raise ValueError('Future context review')
    _,policy,pred=verify_paper_lock(paper_lock)
    if set(pred.ufc_event_date.astype(str).str[:10])!={context['event_date']}:raise ValueError('Context event mismatch')
    expected={frozenset((r.fighter_home_id,r.fighter_away_id)) for r in pred.itertuples()}
    supplied={frozenset((r['home_id'],r['away_id'])) for r in context['verified_pairs']}
    if expected!=supplied:raise ValueError('Card changed; remap identities and generate fresh predictions')
    ids=set(pred.fighter_home_id)|set(pred.fighter_away_id)
    for fact in context['facts']:
        if fact['fighter_id'] not in ids or fact.get('reviewed') is not True:raise ValueError('Unreviewed or unmapped fact')
        if utc(fact['observed_at'])>now:raise ValueError('Future fact')
        if fact['kind'] not in ['missed_weight','replacement','injury','cancelled']:raise ValueError('Unknown context kind')
        from urllib.parse import urlparse
        u=urlparse(fact['source_url'])
        if u.scheme!='https' or not u.hostname:raise ValueError('Source URL required')
    rows=[]
    for r in pred.to_dict('records'):
        facts=[f for f in context['facts'] if f['fighter_id'] in [r['fighter_home_id'],r['fighter_away_id']]]
        eligible=r['home_observed_fights']>=2 and r['away_observed_fights']>=2
        features={s:{k:next((f['value'] for f in facts if f['fighter_id']==r['fighter_'+s+'_id'] and f['kind']==k),None) for k in ['missed_weight','replacement','injury','cancelled']} for s in ['home','away']}
        flags=[]
        if not eligible:flags.append('insufficient_observed_history')
        if facts:flags.append('context_requires_review')
        quote_age=(now-utc(r['odds_collected_at'])).total_seconds()/3600
        if quote_age>24:flags.append('stale_odds')
        rows.append(dict(provider_event_id=r['provider_event_id'],fighter_home=r['fighter_home'],fighter_away=r['fighter_away'],p_home=r['p_home'],p_away=r['p_away'],favored_fighter=r['fighter_home'] if r['p_home']>=.5 else r['fighter_away'],favored_probability=max(r['p_home'],r['p_away']),eligible_history=eligible,context_features=features,context=facts,review_flags=flags,odds_collected_at=r['odds_collected_at'],odds_age_hours=quote_age,recommended_live_stake_dollars=0,paper_action='hold_pending_current_prices_and_review' if flags else 'research_only'))
    payload=dict(locked_at=now.isoformat(),event_date=context['event_date'],event_start=context['event_start'],source_prediction_lock=policy['prediction_lock_id'],source_paper_lock=Path(paper_lock).name,model_sha256=policy['model_sha256'],source_context_sha256=hashlib.sha256(raw).hexdigest(),forecast_type='Reaffirmed original frozen baseline probabilities with newly reviewed context; not a refitted model.',probabilities_adjusted=False,context_coefficient_status='Not trained or validated; no numerical context adjustment applied',original_paper_study_unchanged=True,fights=rows,injury_status=context['injury_status'],limitations=context['review_limitations'])
    blob=json.dumps(payload,sort_keys=True,indent=2).encode();digest=hashlib.sha256(blob).hexdigest();dest=Path(output)/now.strftime('%Y%m%dT%H%M%S%fZ');dest.mkdir(parents=True,exist_ok=False)
    (dest/'forecast.json').write_bytes(blob);(dest/'forecast.sha256').write_text(digest);(dest/'reviewed_context.json').write_bytes(raw)
    return dest


def read_context_lock(directory):
    directory=Path(directory);blob=(directory/'forecast.json').read_bytes()
    if hashlib.sha256(blob).hexdigest()!=(directory/'forecast.sha256').read_text().strip():raise ValueError('Fight-day forecast integrity failure')
    data=json.loads(blob)
    if hashlib.sha256((directory/'reviewed_context.json').read_bytes()).hexdigest()!=data['source_context_sha256']:raise ValueError('Context integrity failure')
    return data
