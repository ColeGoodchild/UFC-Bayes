"""Historical profiles frozen before each event date; no current aggregates."""
from collections import defaultdict
import numpy as np
import pandas as pd

STAT_KEYS = ['sig_str_landed','sig_str_attempted','total_str_landed','total_str_attempted','td_landed','td_attempted','sub_attempts','knockdowns','reversals','control_seconds']


def ratio(n, d):
    return n/d if d > 0 else np.nan


def build_snapshots(fights, stats):
    fights=fights.copy()
    fights['event_date']=pd.to_datetime(fights.event_date).dt.normalize()
    if fights.fight_id.duplicated().any() or stats.duplicated(['fight_id','fighter_id']).any():
        raise ValueError('Duplicate fight/stat keys')
    lookup={(r['fight_id'],r['fighter_id']):r for r in stats.to_dict('records')}
    histories=defaultdict(list)
    elo=defaultdict(lambda:1500.0)
    rows=[]
    for date, group in fights.sort_values(['event_date','fight_id']).groupby('event_date',sort=True):
        pending=[]
        updates=defaultdict(float)
        for fight in group.to_dict('records'):
            ids=[fight['fighter_a_id'],fight['fighter_b_id']]
            if ids[0]==ids[1]: raise ValueError('Same fighter in both corners')
            for i,fid in enumerate(ids):
                opponent=ids[1-i]
                key=(fight['fight_id'],fid)
                if key not in lookup or (fight['fight_id'],opponent) not in lookup:
                    raise ValueError(f'Missing fighter totals: {key}')
                h=histories[fid]
                decisive=[r for r in h if r['outcome'] in ('W','L')]
                complete=[r for r in h if r['complete']]
                minutes=sum(r['duration_seconds'] for r in complete)/60
                own={k:sum(r[k] for r in complete) for k in STAT_KEYS}
                opp={k:sum(r['opp_'+k] for r in complete) for k in STAT_KEYS}
                wins=sum(r['outcome']=='W' for r in h)
                recent=decisive[-3:]
                record=dict(fight_id=fight['fight_id'],fighter_id=fid,event_date=date,
                    pre_observed_fights=len(h),pre_decisive_fights=len(decisive),pre_wins=wins,
                    pre_losses=sum(r['outcome']=='L' for r in h),pre_draws=sum(r['outcome']=='D' for r in h),pre_no_contests=sum(r['outcome']=='NC' for r in h),
                    pre_win_rate=ratio(wins,len(decisive)),pre_recent3_win_rate=ratio(sum(r['outcome']=='W' for r in recent),len(recent)),
                    pre_layoff_days=(date-h[-1]['date']).days if h else np.nan,
                    pre_fights_last365=sum((date-r['date']).days<=365 for r in h),
                    pre_stat_fights=len(complete),pre_minutes=minutes,pre_no_history=int(not h),
                    pre_elo=elo[fid],pre_finish_win_rate=ratio(sum(r['outcome']=='W' and r['method'] in ('KO/TKO','Submission') for r in h),wins),
                    history_latest_date=h[-1]['date'] if h else pd.NaT)
                record.update(pre_sig_str_per_min=ratio(own['sig_str_landed'],minutes),pre_sig_absorbed_per_min=ratio(opp['sig_str_landed'],minutes),
                    pre_sig_accuracy=ratio(own['sig_str_landed'],own['sig_str_attempted']),
                    pre_sig_defense=1-ratio(opp['sig_str_landed'],opp['sig_str_attempted']),
                    pre_td_per15=15*ratio(own['td_landed'],minutes),pre_td_attempts_per15=15*ratio(own['td_attempted'],minutes),
                    pre_td_accuracy=ratio(own['td_landed'],own['td_attempted']),pre_td_defense=1-ratio(opp['td_landed'],opp['td_attempted']),
                    pre_sub_attempts_per15=15*ratio(own['sub_attempts'],minutes),pre_knockdowns_per15=15*ratio(own['knockdowns'],minutes),
                    pre_control_fraction=ratio(own['control_seconds'],minutes*60))
                for window in (3,5):
                    recent_h=h[-window:]
                    valid=[r for r in recent_h if r['complete']]
                    mins=sum(r['duration_seconds'] for r in valid)/60
                    decisive_recent=[r for r in recent_h if r['outcome'] in ('W','L')]
                    prefix=f'pre_last{window}_'
                    record[prefix+'observed_fights']=len(recent_h)
                    record[prefix+'stat_fights']=len(valid)
                    record[prefix+'win_rate']=ratio(sum(r['outcome']=='W' for r in decisive_recent),len(decisive_recent))
                    record[prefix+'sig_per_min']=ratio(sum(r['sig_str_landed'] for r in valid),mins)
                    record[prefix+'sig_absorbed_per_min']=ratio(sum(r['opp_sig_str_landed'] for r in valid),mins)
                    record[prefix+'sig_accuracy']=ratio(sum(r['sig_str_landed'] for r in valid),sum(r['sig_str_attempted'] for r in valid))
                    record[prefix+'sig_defense']=1-ratio(sum(r['opp_sig_str_landed'] for r in valid),sum(r['opp_sig_str_attempted'] for r in valid))
                    record[prefix+'td_per15']=15*ratio(sum(r['td_landed'] for r in valid),mins)
                    record[prefix+'td_defense']=1-ratio(sum(r['opp_td_landed'] for r in valid),sum(r['opp_td_attempted'] for r in valid))
                    record[prefix+'sub_per15']=15*ratio(sum(r['sub_attempts'] for r in valid),mins)
                    record[prefix+'control_fraction']=ratio(sum(r['control_seconds'] for r in valid),mins*60)
                rows.append(record)
                ownrow=lookup[key]; opprow=lookup[(fight['fight_id'],opponent)]
                duration=fight.get('duration_seconds',np.nan)
                entry={k:ownrow.get(k,np.nan) for k in STAT_KEYS}
                entry.update({'opp_'+k:opprow.get(k,np.nan) for k in STAT_KEYS})
                entry.update(date=date,method=fight.get('method'),duration_seconds=duration,
                    outcome='D' if fight['winner']=='draw' else 'NC' if fight['winner']=='no_contest' else 'W' if fight['winner']==('A' if i==0 else 'B') else 'L')
                if fight['winner'] not in ('A','B','draw','no_contest'): raise ValueError('Unknown outcome')
                entry['complete']=pd.notna(duration) and duration>0 and all(pd.notna(entry[k]) and entry[k]>=0 for k in list(STAT_KEYS)+['opp_'+k for k in STAT_KEYS])
                pending.append((fid,entry))
            if fight['winner'] != 'no_contest':
                expected=1/(1+10**((elo[ids[1]]-elo[ids[0]])/400))
                score=1 if fight['winner']=='A' else 0 if fight['winner']=='B' else .5
                delta=32*(score-expected)
                updates[ids[0]]+=delta;updates[ids[1]]-=delta
        for fid,entry in pending: histories[fid].append(entry)
        for fid,delta in updates.items(): elo[fid]+=delta
    out=pd.DataFrame(rows)
    if (out.history_latest_date.notna() & (out.history_latest_date>=out.event_date)).any():
        raise AssertionError('Historical cutoff violated')
    return out


def build_matchups(fights, snapshots):
    # Explicit metadata allowlist excludes outcome method, finish time and duration.
    metadata=['fight_id','event_id','event_date','fighter_a_id','fighter_b_id','weight_class','title_bout','scheduled_rounds','overtime_rounds']
    out=fights[[c for c in metadata if c in fights]].copy()
    features=[c for c in snapshots if c.startswith('pre_')]
    for corner in ('a','b'):
        side=snapshots[['fight_id','fighter_id']+features].rename(columns={'fighter_id':f'fighter_{corner}_id',**{c:f'{corner}_{c}' for c in features}})
        out=out.merge(side,on=['fight_id',f'fighter_{corner}_id'],validate='one_to_one')
    differences={f'diff_{c}':out[f'a_{c}']-out[f'b_{c}'] for c in features}
    out=pd.concat([out,pd.DataFrame(differences,index=out.index)],axis=1)
    out['a_striking_vs_b_defense']=out.a_pre_sig_str_per_min-out.b_pre_sig_absorbed_per_min
    out['b_striking_vs_a_defense']=out.b_pre_sig_str_per_min-out.a_pre_sig_absorbed_per_min
    labels=fights[['fight_id','winner']]
    out=out.merge(labels,on='fight_id',validate='one_to_one')
    out=out[out.winner.isin(['A','B'])].copy()
    out['target']=(out.pop('winner')=='A').astype(int)
    return out
