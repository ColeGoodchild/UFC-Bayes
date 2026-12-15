"""Compare a prespecified round-history family, including a separate rookie cohort."""
import json,hashlib
from datetime import datetime,timezone
import pandas as pd
import numpy as np
from ufc_predictor.config import PROCESSED_DIR,REPORT_DIR
from ufc_predictor.features.round_history import add_round_features
from ufc_predictor.features.asof import build_snapshots,build_matchups,STAT_KEYS
from ufc_predictor.evaluation.research import SymmetricCandidate,metrics,event_bootstrap

def main():
    f=pd.read_parquet(PROCESSED_DIR/'fights.parquet');f=f[pd.to_datetime(f.event_date)<pd.Timestamp('2025-01-01')]
    clean=pd.read_parquet(PROCESSED_DIR/'round_reconstructed_totals.parquet')
    # Unknown statistics stay missing, never silently reuse contaminated totals.
    keys=pd.read_parquet(PROCESSED_DIR/'fight_stats.parquet')[['fight_id','fighter_id']]
    stats=keys.merge(clean,on=['fight_id','fighter_id'],how='left',validate='one_to_one')
    d=build_matchups(f,build_snapshots(f,stats));d.event_date=pd.to_datetime(d.event_date)
    attrs=pd.read_parquet(PROCESSED_DIR/'fighter_attributes.parquet').set_index('fighter_id')
    for side in ['a','b']:d[side+'_age']=(d.event_date-pd.to_datetime(d['fighter_'+side+'_id'].map(attrs.dob))).dt.days/365.2425
    d['diff_age']=d.a_age-d.b_age
    rounds=pd.read_parquet(PROCESSED_DIR/'fight_rounds.parquet')
    d,extra=add_round_features(d,f,rounds);base=json.loads((REPORT_DIR/'symmetric_summary.json').read_text())['features']
    dest=REPORT_DIR/'round_research'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');dest.mkdir(parents=True)
    protocol=dict(features=extra,shrinkage_prior_bouts=5,comparison='Reconstructed-statistics baseline vs same logistic plus prior round persistence; 2019-2024 year-forward. Unreconciled historical statistics missing; outcome history retained.',round_selection='Rounds 1 and 3 both at least 240 seconds; rates use actual exposure',caveats=['Survivor/opponent/pace confounding; not causal fatigue.','Retrospective source not historically timestamp-attested.','Repeated development use; no untouched validation or ROI claim.','Missing round history shrinks toward zero; observation counts supplied.'],input_sha256={n:hashlib.sha256((PROCESSED_DIR/n).read_bytes()).hexdigest() for n in ['fight_rounds.parquet','round_reconstructed_totals.parquet','fights.parquet']})
    (dest/'protocol.json').write_text(json.dumps(protocol,indent=2));frames=[]
    for year in range(2019,2025):
        tr=d.event_date<pd.Timestamp(year,1,1);te=d.event_date.dt.year.eq(year)
        for name,cols in [('baseline',base),('round_history',base+extra)]:
            m=SymmetricCandidate('symmetric_baseline').fit(d.loc[tr,cols],d.loc[tr,'target']);p=m.probability(d.loc[te,cols]);assert np.max(abs(p+m.probability(-d.loc[te,cols])-1))<1e-10
            g=d.loc[te,['fight_id','event_id','event_date','target','a_pre_observed_fights','b_pre_observed_fights']].copy();g['probability']=p;g['candidate']=name;frames.append(g)
        print('Finished',year,flush=True)
    pred=pd.concat(frames);ref=pred[pred.candidate.eq('baseline')].set_index('fight_id').probability;summaries=[]
    for name,g in pred.groupby('candidate'):
        experienced=g.a_pre_observed_fights.ge(2)&g.b_pre_observed_fights.ge(2)
        for pop,mask in [('all',pd.Series(True,index=g.index)),('both_two_prior',experienced),('rookie_matchup',~experienced)]:
            sub=g[mask];summaries.append(dict(candidate=name,population=pop,**metrics(sub.target,sub.probability),**event_bootstrap(sub,ref.loc[sub.fight_id].to_numpy(),draws=5000,alpha=.05/3)))
    pred.to_parquet(dest/'predictions.parquet',index=False);d.to_parquet(dest/'features.parquet',index=False)
    import joblib
    candidate=SymmetricCandidate('symmetric_baseline').fit(d[base+extra],d.target)
    joblib.dump(dict(model=candidate,feature_columns=base+extra,train_end='2024-12-31',status='research_only_not_promoted',source_protocol=protocol),dest/'round_candidate.joblib')
    (dest/'summary.json').write_text(json.dumps(summaries,indent=2));print(pd.DataFrame(summaries).to_string(index=False));print(dest)

if __name__=='__main__':main()
