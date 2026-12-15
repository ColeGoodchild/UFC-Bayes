"""Past-bout round conversion and five-round phase features; no current outcomes."""
from collections import defaultdict
import numpy as np,pandas as pd

PHASE_METRICS=['attempt_rate_change','absorption_rate_change','sig_accuracy_change','td_accuracy_change','control_fraction_change']

def add_research_round_signals(data,fights,rounds):
    groups={fid:g for fid,g in rounds.groupby('fight_id')};history=defaultdict(lambda:defaultdict(float));snap=[];target_ids=set(data.fight_id);features=[]
    def values(fid,is_five):
        h=history[fid];v={}
        for metric in PHASE_METRICS:
            v['late_'+metric]=is_five*h['sum_'+metric]/(h['n_'+metric]+5)
            v['late_'+metric+'_evidence']=is_five*np.log1p(h['n_'+metric])
        for num,den,label in [('r1_kd_finish_wins','r1_kd_scoring_bouts','r1_kd_finish_rate'),('r1_kd_decision_wins','r1_kd_scoring_bouts','r1_kd_decision_rate'),('r1_kd_survived','r1_kd_suffered_bouts','r1_kd_survival_rate')]:v[label]=(h[num]+1)/(h[den]+2)
        v['r1_kd_scoring_evidence']=np.log1p(h['r1_kd_scoring_bouts']);v['r1_kd_suffered_evidence']=np.log1p(h['r1_kd_suffered_bouts'])
        return v
    fs=fights.copy();fs.event_date=pd.to_datetime(fs.event_date)
    for date,group in fs.sort_values(['event_date','fight_id']).groupby('event_date'):
        for f in group.to_dict('records'):
            if f['fight_id'] not in target_ids:continue
            a,b=[values(f[k],float(f['scheduled_rounds']==5)) for k in ['fighter_a_id','fighter_b_id']];snap.append(dict(fight_id=f['fight_id'],**{'research_prior_'+k:a[k]-b[k] for k in a}))
        for f in group.to_dict('records'):
            g=groups.get(f['fight_id'])
            if g is None:continue
            for side,other in [('a','b'),('b','a')]:
                fid=f['fighter_'+side+'_id'];own=g[g.fighter_id.eq(fid)];opp=g[g.fighter_id.eq(f['fighter_'+other+'_id'])];h=history[fid];won=f['winner']==side.upper();finish=str(f['method']).startswith(('KO','TKO','Submission'));decision='Decision' in str(f['method']);ko_loss=f['winner'] in ['A','B'] and not won and str(f['method']).startswith(('KO','TKO'))
                first=own[own['round'].eq(1)];their=opp[opp['round'].eq(1)]
                if len(first)==len(their)==1:
                    kd,absorbed=first.knockdowns.iloc[0],their.knockdowns.iloc[0]
                    if pd.notna(kd) and kd>0:h['r1_kd_scoring_bouts']+=1;h['r1_kd_finish_wins']+=int(won and finish);h['r1_kd_decision_wins']+=int(won and decision)
                    if pd.notna(absorbed) and absorbed>0:h['r1_kd_suffered_bouts']+=1;h['r1_kd_survived']+=int(not ko_loss)
                if f['scheduled_rounds']!=5 or not own['round'].ge(4).any():continue
                def phase(o,p):
                    sec=o.round_seconds.sum();minute=sec/60
                    if minute<=0:return None
                    def ratio(n,d):return n/d if d>0 else np.nan
                    return dict(attempt_rate=o.sig_str_attempted.sum(min_count=len(o))/minute,absorption_rate=p.sig_str_landed.sum(min_count=len(p))/minute,sig_accuracy=ratio(o.sig_str_landed.sum(min_count=len(o)),o.sig_str_attempted.sum(min_count=len(o))),td_accuracy=ratio(o.td_landed.sum(min_count=len(o)),o.td_attempted.sum(min_count=len(o))),control_fraction=o.control_seconds.sum(min_count=len(o))/sec)
                early=phase(own[own['round'].le(3)],opp[opp['round'].le(3)]);late=phase(own[own['round'].ge(4)],opp[opp['round'].ge(4)])
                if early is None or late is None:continue
                for metric in PHASE_METRICS:
                    k=metric.removesuffix('_change');v=late[k]-early[k]
                    if np.isfinite(v):h['sum_'+metric]+=v;h['n_'+metric]+=1
    result=data.merge(pd.DataFrame(snap),on='fight_id',validate='one_to_one');features=[c for c in result if c.startswith('research_prior_')];return result,features
