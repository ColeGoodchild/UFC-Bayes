"""Exploratory pre-event features; current profiles are not historical attestation."""
from collections import defaultdict
import numpy as np
import pandas as pd


def add_signal_features(data,fights,stats,attributes):
    d=data.copy();d['event_date']=pd.to_datetime(d.event_date)
    if fights.fight_id.duplicated().any() or stats.duplicated(['fight_id','fighter_id']).any():raise ValueError('Duplicate source keys')
    lookup=stats.set_index(['fight_id','fighter_id']);history=defaultdict(lambda:dict(five_bouts=0,late_minutes=0,kd_absorbed=0,ko_losses=0,kd_scoring_bouts=0,kd_finish_wins=0,kd_suffered_bouts=0,kd_survived_bouts=0))
    snapshots=[]
    f=fights.copy();f['event_date']=pd.to_datetime(f.event_date)
    for date,group in f.sort_values(['event_date','fight_id']).groupby('event_date'):
        updates=[]
        for r in group.to_dict('records'):
            for side,other in [('a','b'),('b','a')]:
                fighter=r['fighter_'+side+'_id'];opponent=r['fighter_'+other+'_id'];own=lookup.loc[(r['fight_id'],fighter)];opp=lookup.loc[(r['fight_id'],opponent)]
                snapshots.append(dict(fight_id=r['fight_id'],fighter_id=fighter,**history[fighter]))
                won=r['winner']==side.upper();scored=own.knockdowns>0;suffered=opp.knockdowns>0
                updates.append((fighter,dict(five_bouts=int(r['scheduled_rounds']==5),late_minutes=max(0,r['duration_seconds']/60-15),kd_absorbed=float(opp.knockdowns),ko_losses=int(not won and r['winner'] in ['A','B'] and r['method']=='KO/TKO'),kd_scoring_bouts=int(scored),kd_finish_wins=int(scored and won and r['method'] in ['KO/TKO','Submission']),kd_suffered_bouts=int(suffered),kd_survived_bouts=int(suffered and not (not won and r['winner'] in ['A','B'] and r['method']=='KO/TKO')))))
        for fid,change in updates:
            for k,v in change.items():history[fid][k]+=v
    snap=pd.DataFrame(snapshots);attr=attributes.set_index('fighter_id')
    fields=list(history[next(iter(history))])
    for side in ['a','b']:
        d=d.merge(snap.rename(columns={'fighter_id':'fighter_'+side+'_id',**{k:side+'_'+k for k in fields}}),on=['fight_id','fighter_'+side+'_id'],validate='one_to_one')
        for k in ['height_inches','reach_inches','stance']:d[side+'_'+k]=d['fighter_'+side+'_id'].map(attr[k])
    light=d.weight_class.isin(['Flyweight Bout','Bantamweight Bout','Featherweight Bout','Lightweight Bout']) | (d.weight_class.str.contains('Flyweight|Bantamweight|Featherweight|Lightweight')&~d.weight_class.str.startswith("Women's")&~d.weight_class.str.contains('Light Heavyweight'))
    heavy=d.weight_class.str.contains('Heavyweight')&~d.weight_class.str.startswith("Women's")
    # Handle UFC prefixes while keeping women's and middle divisions separate.
    light=light & ~d.weight_class.str.contains("Women")
    groups={}
    def add(group,name,a,b):
        c='signal_'+name;d[c]=a-b;groups.setdefault(group,[]).append(c)
    for knot in [28,32,35,38]:
        for label,mask in [('light',light),('heavy',heavy)]:add('age_mileage',f'age_over_{knot}_{label}',(d.a_age-knot).clip(lower=0)*mask,(d.b_age-knot).clip(lower=0)*mask)
    for side in ['a','b']:
        d[side+'_absorbed_proxy']=d[side+'_pre_sig_absorbed_per_min']*d[side+'_pre_minutes']
    add('age_mileage','log_absorbed',np.log1p(d.a_absorbed_proxy),np.log1p(d.b_absorbed_proxy))
    add('age_mileage','age_minutes',(d.a_age-30)*np.log1p(d.a_pre_minutes),(d.b_age-30)*np.log1p(d.b_pre_minutes))
    for k in ['height_inches','reach_inches']:
        add('reach_style',k,d['a_'+k],d['b_'+k])
        add('reach_style',k+'_missing',d['a_'+k].isna().astype(float),d['b_'+k].isna().astype(float))
    reach=d.a_reach_inches-d.b_reach_inches
    for k in ['pre_td_attempts_per15','pre_sig_str_per_min']:
        c='signal_reach_x_mean_'+k;d[c]=reach*(d['a_'+k]+d['b_'+k])/2;groups['reach_style'].append(c)
    sa=d.a_stance.eq('Southpaw').astype(float);sb=d.b_stance.eq('Southpaw').astype(float)
    for label,mask in [('all',pd.Series(1,index=d.index)),('light',light),('heavy',heavy)]:add('stance','southpaw_'+label,sa*mask,sb*mask)
    add('stance','switch',d.a_stance.eq('Switch').astype(float),d.b_stance.eq('Switch').astype(float))
    for k in ['five_bouts','late_minutes']:add('five_round_experience',k,d['a_'+k]*d.scheduled_rounds.eq(5),d['b_'+k]*d.scheduled_rounds.eq(5))
    add('five_round_experience','first_observed_five',d.a_five_bouts.eq(0).astype(float)*d.scheduled_rounds.eq(5),d.b_five_bouts.eq(0).astype(float)*d.scheduled_rounds.eq(5))
    for k in ['kd_absorbed','ko_losses']:add('durability',k,np.log1p(d['a_'+k]),np.log1p(d['b_'+k]))
    for numerator,denom,label in [('kd_finish_wins','kd_scoring_bouts','kd_finish_rate'),('kd_survived_bouts','kd_suffered_bouts','kd_bout_survival')]:
        add('durability',label,(d['a_'+numerator]+1)/(d['a_'+denom]+2),(d['b_'+numerator]+1)/(d['b_'+denom]+2))
    add('layoff','log_layoff',np.log1p(d.a_pre_layoff_days),np.log1p(d.b_pre_layoff_days))
    add('layoff','layoff_over_year',d.a_pre_layoff_days.ge(365).astype(float),d.b_pre_layoff_days.ge(365).astype(float))
    add('layoff','age_log_layoff',(d.a_age-30)*np.log1p(d.a_pre_layoff_days),(d.b_age-30)*np.log1p(d.b_pre_layoff_days))
    for k in ['pre_sig_str_per_min','pre_sub_attempts_per15']:
        add('control_interaction','control_x_'+k,d.a_pre_control_fraction*d['a_'+k],d.b_pre_control_fraction*d['b_'+k])
    return d,groups
