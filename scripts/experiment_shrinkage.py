"""Fixed sparse-history candidates on chronological development folds only."""
import json,hashlib
from pathlib import Path
from datetime import datetime,timezone
from importlib.metadata import version
import numpy as np
import pandas as pd
from ufc_predictor.config import PROCESSED_DIR,REPORT_DIR
from ufc_predictor.features.shrinkage import HistoryShrinkage
from ufc_predictor.evaluation.research import SymmetricCandidate,metrics,event_bootstrap,calibration_table

CANDIDATES={'baseline':None,'history_shrink3':(3,False),'history_shrink10':(10,False),'history_and_adjusted_shrink3':(3,True)}


def main():
    data=pd.read_parquet(PROCESSED_DIR/'development_rolling_dataset.parquet');data.event_date=pd.to_datetime(data.event_date)
    if data.event_date.max()>=pd.Timestamp('2025-01-01'):raise ValueError('Development-only cutoff violated')
    sources=[]
    for file in (REPORT_DIR/'research').glob('*/protocol.json'):
        protocol=json.loads(file.read_text())
        if protocol.get('experiment')=='opponent_adjustment_and_odd_calibration':sources.append(file.parent)
    source=sorted(sources)[-1];profiles=pd.read_parquet(source/'opponent_adjusted_profiles.parquet')
    from ufc_predictor.features.opponent_adjusted import add_adjusted_differences
    data=add_adjusted_differences(data,profiles)
    if len(data)!=5282 or data.fight_id.duplicated().any():raise ValueError('Development coverage changed')
    base=json.loads((REPORT_DIR/'symmetric_summary.json').read_text())['features']
    run=REPORT_DIR/'research'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');run.mkdir(parents=True)
    script=Path(__file__);module=script.parents[1]/'src/ufc_predictor/features/shrinkage.py'
    protocol=dict(created_at=datetime.now(timezone.utc).isoformat(),experiment='sparse_history_shrinkage',candidates=CANDIDATES,prior='Common empirical A/B feature mean fitted only on earlier training rows; side-wise shrinkage n/(n+k); odd missingness indicators.',adjusted_prior='Zero performance residual, weighted by qualifying observed fights; both side profiles retained even when only one is known.',outer_years=list(range(2019,2025)),versions={p:version(p) for p in ['numpy','pandas','scikit-learn']},code_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [script,module]},source_profiles=str(source.relative_to(REPORT_DIR)),source_profiles_sha256=hashlib.sha256((source/'opponent_adjusted_profiles.parquet').read_bytes()).hexdigest(),dataset_sha256=hashlib.sha256((PROCESSED_DIR/'development_rolling_dataset.parquet').read_bytes()).hexdigest(),notes=['Fixed k=3 and k=10 candidates, not a retrospective search over many strengths.','Prior fitting and all preprocessing occur inside each chronological training fold.','Nested candidate choice uses the previous year with its own earlier-trained priors, never outer labels.','Previously inspected development years; not new holdout or return evidence.','No live model, paper strategy, odds collection, cloud or billing change.'])
    (run/'protocol.json').write_text(json.dumps(protocol,indent=2));cache={};priors=[]
    def probability(year,name):
        key=(year,name)
        if key in cache:return cache[key]
        train=data.event_date<pd.Timestamp(year,1,1);test=data.event_date.dt.year==year
        if data.loc[train,'event_date'].max()>=data.loc[test,'event_date'].min():raise ValueError('Temporal overlap')
        if name=='baseline':x=data[base]
        else:
            k,adjusted=CANDIDATES[name];transform=HistoryShrinkage(base,k,adjusted).fit(data.loc[train]);x=transform.transform(data)
            priors.append(dict(validation_year=year,candidate=name,strength=k,priors=transform.priors_))
        model=SymmetricCandidate('symmetric_baseline').fit(x.loc[train],data.loc[train,'target']);p=model.probability(x.loc[test])
        if np.max(abs(p+model.probability(-x.loc[test])-1))>1e-12:raise ValueError('Symmetry violated')
        cache[key]=p;return p
    frames=[];folds=[];selections=[]
    for year in range(2019,2025):
        losses={}
        for name in CANDIDATES:
            prior=probability(year-1,name);losses[name]=metrics(data.loc[data.event_date.dt.year==year-1,'target'],prior)['log_loss']
            p=probability(year,name);f=data.loc[data.event_date.dt.year==year,['fight_id','event_id','event_date','target','a_pre_observed_fights','b_pre_observed_fights']].copy();f['candidate']=name;f['year']=year;f['probability']=p;frames.append(f);folds.append(dict(candidate=name,year=year,**metrics(f.target,p)))
        selected=min(losses,key=lambda k:(losses[k],k));selections.append(dict(outer_year=year,selected=selected,prior_year_losses=losses))
        f=next(f for f in reversed(frames) if f.candidate.iloc[0]==selected and f.year.iloc[0]==year).copy();f['candidate']='nested_selection';frames.append(f)
        print('Completed',year,'selected',selected,flush=True)
    pred=pd.concat(frames,ignore_index=True);baseline=pred[pred.candidate=='baseline'].set_index('fight_id');summaries=[];groups=[]
    for name,g in pred.groupby('candidate'):
        summaries.append(dict(candidate=name,**metrics(g.target,g.probability),**event_bootstrap(g,baseline.loc[g.fight_id,'probability'].to_numpy())))
        sparse=g[['a_pre_observed_fights','b_pre_observed_fights']].min(axis=1)<=2
        for group,mask in [('minimum_history_0_to_2',sparse),('minimum_history_3_plus',~sparse)]:groups.append(dict(candidate=name,group=group,**metrics(g.loc[mask,'target'],g.loc[mask,'probability'])))
        favorite=g.copy();favorite['target']=((g.probability>=.5)==g.target.astype(bool)).astype(int);favorite['probability']=np.maximum(g.probability,1-g.probability);calibration_table(favorite).to_csv(run/(name+'_favorite_calibration.csv'),index=False)
    summaries=sorted(summaries,key=lambda r:r['log_loss']);pred.to_parquet(run/'chronological_predictions.parquet',index=False);pd.DataFrame(folds).to_csv(run/'fold_metrics.csv',index=False);pd.DataFrame(groups).to_csv(run/'experience_metrics.csv',index=False)
    for name,value in [('candidate_summary.json',summaries),('nested_selections.json',selections),('training_priors.json',priors)]:(run/name).write_text(json.dumps(value,indent=2))
    print(json.dumps(summaries,indent=2));print('Saved:',run)

if __name__=='__main__':main()
