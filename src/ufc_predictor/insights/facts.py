"""Descriptive observed-history evidence, separate from model probabilities."""
import pandas as pd


def fighter_facts(fights, fighter_id, event_date, history_end=None):
    cutoff=pd.Timestamp(event_date).normalize()
    dates=pd.to_datetime(fights.event_date).dt.normalize()
    mask=dates.lt(cutoff)
    if history_end is not None and pd.notna(history_end):mask &= dates.le(pd.Timestamp(history_end).normalize())
    history=fights[mask & (fights.fighter_a_id.eq(fighter_id)|fights.fighter_b_id.eq(fighter_id))].copy()
    history=history.sort_values(['event_date','fight_id'])
    if history.fight_id.duplicated().any():raise ValueError('Duplicate history fights')
    entries=[]
    for r in history.to_dict('records'):
        side='A' if r['fighter_a_id']==fighter_id else 'B'
        outcome='W' if r['winner']==side else 'L' if r['winner'] in ['A','B'] else 'D' if r['winner']=='draw' else 'NC' if r['winner']=='no_contest' else None
        if outcome is None:raise ValueError('Unknown history outcome')
        entries.append(dict(fight_id=r['fight_id'],event_date=str(r['event_date'])[:10],outcome=outcome,method=r['method'],source_url=r['fight_url']))
    decisive=[r for r in entries if r['outcome'] in ['W','L']]
    streak=0
    for r in reversed(decisive):
        if r['outcome']!=decisive[-1]['outcome']:break
        streak+=1
    recent=entries[-5:]
    ko=sum(r['outcome']=='W' and str(r['method']).lower() in ['ko','tko','ko/tko'] for r in recent)
    sub=sum(r['outcome']=='W' and str(r['method']).lower()=='submission' for r in recent)
    pros=[];cons=[]
    if streak:
        text=f"{streak}-fight {'win' if decisive[-1]['outcome']=='W' else 'losing'} streak in observed decisive UFC bouts (draws/NC skipped)."
        (pros if decisive[-1]['outcome']=='W' else cons).append(text)
    if recent:
        if ko:pros.append(f"KO/TKO wins in {ko} of the last {len(recent)} observed UFC bouts.")
        if sub:pros.append(f"Submission wins in {sub} of the last {len(recent)} observed UFC bouts.")
    return dict(fighter_id=fighter_id,observed_bouts=len(entries),pros=pros,cons=cons,
        recent_bouts=recent,streak_evidence=decisive[-streak:] if streak else [],
        last_observed_date=entries[-1]['event_date'] if entries else None,
        unknown=['Official weigh-in result','Short-notice replacement status','Injury/camp context'],
        context='Observed UFC history only, not full career record. Descriptive facts, not measured probability contributions.')
