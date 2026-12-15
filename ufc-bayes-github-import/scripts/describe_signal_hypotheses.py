"""Descriptive associations only; current-bout outcomes never become pre-fight inputs."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from ufc_predictor.config import PROCESSED_DIR,REPORT_DIR
from ufc_predictor.features.signal_research import add_signal_features


def division(value):
    for name in ['Light Heavyweight','Heavyweight','Welterweight','Middleweight','Lightweight','Featherweight','Bantamweight','Flyweight','Strawweight']:
        if name in value:return ("Women's " if "Women's" in value else '')+name
    return 'Other'


def main():
    dest=sorted((REPORT_DIR/'signal_research').iterdir())[-1]
    d=pd.read_parquet(PROCESSED_DIR/'development_rolling_dataset.parquet');f=pd.read_parquet(PROCESSED_DIR/'fights.parquet');f=f[pd.to_datetime(f.event_date)<pd.Timestamp('2025-01-01')];st=pd.read_parquet(PROCESSED_DIR/'fight_stats.parquet');attrs=pd.read_parquet(PROCESSED_DIR/'fighter_attributes.parquet')
    d,_=add_signal_features(d,f,st,attrs);d['division']=d.weight_class.map(division)
    mixed=d[((d.a_stance=='Southpaw')&(d.b_stance=='Orthodox'))|((d.b_stance=='Southpaw')&(d.a_stance=='Orthodox'))].copy();mixed['southpaw_won']=np.where(mixed.a_stance=='Southpaw',mixed.target,1-mixed.target)
    mixed.groupby('division').agg(n=('fight_id','size'),wins=('southpaw_won','sum'),win_rate=('southpaw_won','mean')).to_csv(dest/'stance_canonical_divisions.csv')
    rows=[];stats=st.set_index(['fight_id','fighter_id']);findex=f.set_index('fight_id')
    for r in d.to_dict('records'):
        bout=findex.loc[r['fight_id']]
        for side,other in [('a','b'),('b','a')]:
            own=stats.loc[(r['fight_id'],r['fighter_'+side+'_id'])];opp=stats.loc[(r['fight_id'],r['fighter_'+other+'_id'])];won=bool(r['target']) if side=='a' else not bool(r['target'])
            rows.append(dict(fight_id=r['fight_id'],event_id=r['event_id'],fighter_id=r['fighter_'+side+'_id'],division=r['division'],age=r[side+'_age'],layoff_days=r[side+'_pre_layoff_days'],observed_prior=r[side+'_pre_observed_fights'],prior_minutes=r[side+'_pre_minutes'],won=won,scheduled_five=bout.scheduled_rounds==5,first_observed_five=r[side+'_five_bouts']==0,scored_knockdown=own.knockdowns>0,suffered_knockdown=opp.knockdowns>0,finish_win=won and bout.method in ['KO/TKO','Submission'],decision_win=won and 'Decision' in bout.method,decision='Decision' in bout.method,control_diff=own.control_seconds-opp.control_seconds,sig_diff=own.sig_str_landed-opp.sig_str_landed))
    rows=pd.DataFrame(rows);rows['age_band']=pd.cut(rows.age,[0,25,30,35,40,100],right=False);rows['layoff_band']=pd.cut(rows.layoff_days,[-1,180,365,730,100000],labels=['<=180d','181-365d','366-730d','>730d'])
    for col in ['age_band','layoff_band']:
        rows.groupby(['division',col],observed=True).agg(n=('fight_id','size'),win_rate=('won','mean')).to_csv(dest/(col+'_descriptive.csv'))
    kd=rows[rows.scored_knockdown].groupby('division').agg(fighter_bouts=('fight_id','size'),win_rate=('won','mean'),finish_win_rate=('finish_win','mean'),decision_win_rate=('decision_win','mean'));kd.to_csv(dest/'knockdown_bout_associations.csv')
    rows[rows.scheduled_five].groupby('first_observed_five').agg(fighter_bouts=('fight_id','size'),win_rate=('won','mean')).to_csv(dest/'five_round_experience_descriptive.csv')
    control=rows[rows.decision & rows.control_diff.gt(0)&rows.sig_diff.lt(0)]
    summary=dict(knockdown_scoring_fighter_bouts=int(rows.scored_knockdown.sum()),knockdown_scoring_win_rate=float(rows.loc[rows.scored_knockdown,'won'].mean()),knockdown_scoring_finish_win_rate=float(rows.loc[rows.scored_knockdown,'finish_win'].mean()),knockdown_scoring_decision_win_rate=float(rows.loc[rows.scored_knockdown,'decision_win'].mean()),decision_more_control_fewer_sig_strikes_n=len(control),decision_more_control_fewer_sig_strikes_win_rate=float(control.won.mean()),caveat='Post-bout associations, not timestamped knockdown conversion or causal scoring thresholds. Fighter rows can share a bout. No independent-row inference.')
    (dest/'additional_descriptive.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));print((dest/'stance_canonical_divisions.csv').read_text());print((dest/'five_round_experience_descriptive.csv').read_text())

if __name__=='__main__':main()
