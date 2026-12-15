"""Prior-bout round persistence features. No target-fight statistics enter inputs."""
from collections import defaultdict
import numpy as np
import pandas as pd

METRICS=['output_change','absorption_change','accuracy_change','td_defense_change','control_change']

def add_round_features(data,fights,rounds):
    if rounds.duplicated(['fight_id','fighter_id','round']).any():raise ValueError('Duplicate round keys')
    lookup={}
    for fid,g in rounds.groupby('fight_id'):
        ids=g.fighter_id.unique()
        if len(ids)!=2:raise ValueError('Expected paired fighters')
        for fighter in ids:
            a=g[g.fighter_id.eq(fighter)].set_index('round');b=g[~g.fighter_id.eq(fighter)].set_index('round')
            if not {1,3}.issubset(a.index) or min(a.loc[[1,3],'round_seconds'])<240:continue
            def values(r):
                own=a.loc[r];opp=b.loc[r];minutes=own.round_seconds/60
                return [own.sig_str_attempted/minutes,opp.sig_str_landed/minutes,own.sig_str_landed/own.sig_str_attempted if own.sig_str_attempted else np.nan,1-opp.td_landed/opp.td_attempted if opp.td_attempted else np.nan,own.control_seconds/own.round_seconds]
            lookup[(fid,fighter)]=np.asarray(values(3))-np.asarray(values(1))
    sums=defaultdict(lambda:np.zeros(5));counts=defaultdict(lambda:np.zeros(5));snap=[]
    fs=fights.copy();fs['event_date']=pd.to_datetime(fs.event_date)
    for date,g in fs.sort_values(['event_date','fight_id']).groupby('event_date'):
        pending=[]
        for r in g.to_dict('records'):
            row={'fight_id':r['fight_id']}
            for side in ['a','b']:
                fighter=r['fighter_'+side+'_id'];mean=sums[fighter]/(counts[fighter]+5)
                for i,k in enumerate(METRICS):
                    row[side+'_'+k]=mean[i];row[side+'_'+k+'_n']=np.log1p(counts[fighter][i])
                if (r['fight_id'],fighter) in lookup:pending.append((fighter,lookup[(r['fight_id'],fighter)]))
            snap.append(row)
        for fighter,v in pending:
            valid=np.isfinite(v);sums[fighter][valid]+=v[valid];counts[fighter][valid]+=1
    d=data.merge(pd.DataFrame(snap),on='fight_id',validate='one_to_one');features=[]
    for k in METRICS:
        for suffix in ['', '_n']:
            col='round_prior_'+k+suffix;d[col]=d['a_'+k+suffix]-d['b_'+k+suffix];features.append(col)
    return d,features
