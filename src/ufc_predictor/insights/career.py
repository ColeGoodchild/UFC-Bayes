"""Reviewed career context and exploratory record-adjusted opposition measures."""
import math
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse
import pandas as pd


def history_source(data_dir, processed, audited=False, detailed=False):
    root=Path(data_dir)
    choices=([root/'notebook/detailed_rounds/fight_history_full.parquet'] if detailed else [])+([root/'notebook/audited_fights.parquet'] if audited else [])+[Path(processed)/'fights.parquet']
    return next((p for p in choices if p.exists()),None)


def validate_review(profile):
    if profile.get('validation_status')!='reviewed':return False
    if not profile.get('fighter_name') or not profile.get('official_profile_url'):return False
    for key in ['pro_wins','pro_losses','pro_draws','pro_no_contests']:
        x=profile.get(key)
        if x is not None and (not isinstance(x,int) or x<0):return False
    for key in ['height_inches','reach_inches']:
        x=profile.get(key)
        if x is not None and (not isinstance(x,(int,float)) or not math.isfinite(x) or not 40<=x<=100):return False
    for source in profile.get('sources',[]):
        if urlparse(source['url']).scheme!='https':return False
    if len({urlparse(s['url']).hostname for s in profile.get('sources',[])})<2:return False
    bouts=profile.get('bouts',[])
    if bouts:
        for key,code in [('pro_wins','W'),('pro_losses','L'),('pro_draws','D'),('pro_no_contests','NC')]:
            if sum(b.get('outcome')==code for b in bouts)!=profile.get(key):return False
        for bout in bouts:
            try:day=pd.Timestamp(bout['event_date'])
            except (ValueError,KeyError):return False
            if pd.isna(day):return False
            for key in ['opponent_record_before','fighter_record_before']:
                value=bout.get(key)
                if value is not None and any(not isinstance(value.get(k),int) or value[k]<0 for k in ['wins','losses','draws']):return False
    return True


def career_context(profile, event_date, history_end=None):
    """Current reported totals are timestamped; historical locks never inherit them as as-of facts."""
    if not validate_review(profile):return None
    result=dict(profile)
    result['scope']='Current reviewed career enrichment; collected after prediction, not a frozen prediction input.'
    cutoff=pd.Timestamp(event_date).normalize()
    if history_end is not None and pd.notna(history_end):cutoff=min(cutoff,pd.Timestamp(history_end).normalize()+pd.Timedelta(days=1))
    rows=[dict(r) for r in profile.get('bouts',[]) if pd.Timestamp(r['event_date'])<cutoff]
    rows.sort(key=lambda r:(r['event_date'],r.get('sequence',0)))
    decisive=[r for r in rows if r['outcome'] in ['W','L']]
    streak=[]
    for r in reversed(decisive):
        if r['outcome']!=decisive[-1]['outcome']:break
        streak.append(r)
    result.update(career_streak_length=len(streak) if rows else None,career_streak_outcome=streak[0]['outcome'] if streak else None,career_streak_scope='Professional MMA ledger before history cutoff; draws/NC skipped; amateur and TUF exhibitions excluded.',recent_bouts=list(reversed(rows[-5:])),promotions=dict(Counter(r['promotion'] for r in rows if r['promotion']!='UFC')),ledger_bouts=len(rows))
    result['career_win_streak']=len(streak) if streak and streak[0]['outcome']=='W' else 0 if rows else None
    result['finish_rate']=(profile.get('ko_wins',0)+profile.get('submission_wins',0))/profile['pro_wins'] if profile.get('ko_wins') is not None and profile.get('submission_wins') is not None and profile.get('pro_wins') else None
    recent=rows[-5:];valid=[]
    for r in recent:
        record=r.get('opponent_record_before');own=r.get('fighter_record_before')
        if r.get('opponent_identity_conflict') or r['outcome'] not in ['W','L'] or not record or not own:continue
        ow,ol=record['wins'],record['losses'];fw,fl=own['wins'],own['losses']
        if ow+ol==0:continue
        q=(ow+.5)/(ow+ol+1);ownq=(fw+.5)/(fw+fl+1)
        expected=1/(1+math.exp(-(math.log(ownq/(1-ownq))-math.log(q/(1-q)))))
        r['opponent_smoothed_win_rate']=q;r['record_only_expected_win_rate']=expected
        valid.append((r,q,(1 if r['outcome']=='W' else 0)-expected))
    n=len(valid)
    result['competition']=dict(recent_bouts=len(recent),valid_record_pairs=n,opponent_record_coverage=n/len(recent) if recent else None,mean_opponent_smoothed_win_rate=sum(x[1] for x in valid)/n if n else None,record_adjusted_performance=100*sum(x[2] for x in valid)/(n+5) if n>=3 else None,prior_ufc_opponents=sum((r.get('opponent_prior_ufc_bouts') or 0)>0 for r in recent),prior_ufc_opponent_coverage=sum(r.get('opponent_ufc_identity_status')=='matched' for r in recent),method='Last five professional MMA bouts; Jeffreys-smoothed pre-bout W/L records; expected win = sigmoid(logit(own rate)-logit(opponent rate)); residual sum/(n+5), displayed in points only with >=3 valid opponents. Draws/NC omitted from rates.',limitations='Exploratory record proxy, not calibrated skill, promotion quality or fight probability. Records depend on schedule strength. Unmatched opponents have unknown UFC experience, not proven zero. No numerical promotion discount.')
    return result
