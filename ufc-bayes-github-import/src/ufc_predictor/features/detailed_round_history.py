"""Round-specific and target/position summaries, frozen before each event date."""
from collections import defaultdict
import numpy as np
import pandas as pd
from ..data.detailed_rounds import BREAKDOWNS

ROUND_METRICS=['sig_output','sig_absorption','sig_attempt_rate','sig_accuracy','td_rate','td_attempt_rate','td_defense','control_fraction','kd_rate','kd_absorbed_rate','sub_attempt_rate','reversal_rate','total_strike_rate','log_minutes','log_rounds','log_control_minutes']
BREAK_METRICS=['landed_rate','absorbed_rate','accuracy','landed_share','log_minutes']

def add_detailed_features(data,fights,rounds):
    if rounds.duplicated(['fight_id','fighter_id','round']).any():raise ValueError('Duplicate fighter rounds')
    # Each stored round has one row per fighter. No per-fight/current target
    # totals are joined to the prediction feature matrix.
    fight_lookup={fid:g for fid,g in rounds.groupby('fight_id')}
    totals=defaultdict(lambda:defaultdict(lambda:defaultdict(float)))
    snap=[];names=[f'r{r}_{k}' for r in range(1,6) for k in ROUND_METRICS]+[f'{p}_{k}' for p in BREAKDOWNS for k in BREAK_METRICS]
    def values(fid):
        out={}
        for rnd in range(1,6):
            t=totals[fid]['r'+str(rnd)];minutes=t['seconds']/60;den=minutes+5
            out.update({f'r{rnd}_{k}':v for k,v in dict(sig_output=t['sig_landed']/den,sig_absorption=t['opp_sig_landed']/den,sig_attempt_rate=t['sig_attempted']/den,sig_accuracy=(t['sig_landed']+1)/(t['sig_attempted']+2),td_rate=15*t['td_landed']/den,td_attempt_rate=15*t['td_attempted']/den,td_defense=1-(t['opp_td_landed']+1)/(t['opp_td_attempted']+2),control_fraction=t['control_seconds']/(t['control_exposure_seconds']+300),kd_rate=15*t['knockdowns']/den,kd_absorbed_rate=15*t['opp_knockdowns']/den,sub_attempt_rate=15*t['sub_attempts']/den,reversal_rate=15*t['reversals']/den,total_strike_rate=t['total_str_landed']/den,log_minutes=np.log1p(minutes),log_rounds=np.log1p(t['rounds']),log_control_minutes=np.log1p(t['control_exposure_seconds']/60)).items()})
        for p in BREAKDOWNS:
            t=totals[fid][p];minutes=t['seconds']/60
            out.update({p+'_'+k:v for k,v in dict(landed_rate=t['landed']/(minutes+5),absorbed_rate=t['absorbed']/(minutes+5),accuracy=(t['landed']+1)/(t['attempted']+2),landed_share=(t['landed']+1)/(t['sig_landed']+3),log_minutes=np.log1p(minutes)).items()})
        return out
    fs=fights.copy();fs.event_date=pd.to_datetime(fs.event_date)
    target_ids=set(data.fight_id)
    for date,group in fs.sort_values(['event_date','fight_id']).groupby('event_date'):
        for f in group.to_dict('records'):
            if f['fight_id'] in target_ids:
                a,b=values(f['fighter_a_id']),values(f['fighter_b_id']);snap.append(dict(fight_id=f['fight_id'],**{'detailed_prior_'+k:a[k]-b[k] for k in names}))
        # All target snapshots for this date precede every update for this date.
        for f in group.to_dict('records'):
            g=fight_lookup.get(f['fight_id'])
            if g is None:continue
            ids=[f['fighter_a_id'],f['fighter_b_id']]
            lookup={(r['fighter_id'],r['round']):r for r in g.to_dict('records')}
            for (fid,rnd),r in lookup.items():
                opp=lookup.get((ids[1] if fid==ids[0] else ids[0],rnd))
                if opp is None or r['round_seconds']<=0 or r['round_seconds']!=opp['round_seconds']:continue
                core=['sig_str_landed','sig_str_attempted','td_landed','td_attempted','knockdowns','sub_attempts','reversals','total_str_landed']
                if not all(pd.notna(r.get(k)) and pd.notna(opp.get(k)) for k in core):continue
                if rnd in range(1,6):
                    t=totals[fid]['r'+str(rnd)];t['seconds']+=r['round_seconds'];t['rounds']+=1
                    for src,dst in [('sig_str_landed','sig_landed'),('sig_str_attempted','sig_attempted'),('td_landed','td_landed'),('td_attempted','td_attempted'),('knockdowns','knockdowns'),('sub_attempts','sub_attempts'),('reversals','reversals'),('total_str_landed','total_str_landed')]:t[dst]+=r[src]
                    if pd.notna(r.get('control_seconds')):t['control_seconds']+=r['control_seconds'];t['control_exposure_seconds']+=r['round_seconds']
                    for src,dst in [('sig_str_landed','opp_sig_landed'),('td_landed','opp_td_landed'),('td_attempted','opp_td_attempted'),('knockdowns','opp_knockdowns')]:t[dst]+=opp[src]
                if not (r.get('breakdown_valid',False) and opp.get('breakdown_valid',False)):continue
                for p in BREAKDOWNS:
                    cols=[p+'_landed',p+'_attempted']
                    if not all(pd.notna(r.get(k)) and pd.notna(opp.get(k)) for k in cols):continue
                    t=totals[fid][p];t['seconds']+=r['round_seconds'];t['landed']+=r[p+'_landed'];t['attempted']+=r[p+'_attempted'];t['absorbed']+=opp[p+'_landed'];t['sig_landed']+=r['sig_str_landed']
    features=['detailed_prior_'+k for k in names]
    return data.merge(pd.DataFrame(snap),on='fight_id',validate='one_to_one'),features
