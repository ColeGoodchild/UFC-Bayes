"""Fixed richer-record candidates on already-inspected development years."""
import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
from ufc_predictor.config import PROCESSED_DIR,REPORT_DIR
from ufc_predictor.features.records import build_record_snapshots,add_record_differences,RECORD_FIELDS
from ufc_predictor.features.shrinkage import HistoryShrinkage
from ufc_predictor.evaluation.research import SymmetricCandidate,metrics,event_bootstrap
from ufc_predictor.evaluation.forest_research import SymmetricForest

NAMES=['baseline','record_logistic','record_shrink3','record_forest']


def main():
    data=pd.read_parquet(PROCESSED_DIR/'development_rolling_dataset.parquet');data.event_date=pd.to_datetime(data.event_date)
    if data.event_date.max()>=pd.Timestamp('2025-01-01'):raise ValueError('Development cutoff violated')
    fights=pd.read_parquet(PROCESSED_DIR/'fights.parquet');fights=fights[pd.to_datetime(fights.event_date)<pd.Timestamp('2025-01-01')]
    profiles=build_record_snapshots(fights);data=add_record_differences(data,profiles)
    base=json.loads((REPORT_DIR/'symmetric_summary.json').read_text())['features'];extended=base+['diff_'+f for f in RECORD_FIELDS]
    run=REPORT_DIR/'research'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');run.mkdir(parents=True)
    module=Path(__file__).parents[1]/'src/ufc_predictor/features/records.py'
    protocol=dict(experiment='observed_ufc_streak_and_finish_history',created_at=datetime.now(timezone.utc).isoformat(),candidates=NAMES,
        features=RECORD_FIELDS,outer_years=list(range(2019,2025)),streak_definition='Consecutive decisive W/L outcomes only; draws and NC ignored; longest streak counts decisive wins.',
        chronology='All same-date snapshots built before any date updates; current and future methods/outcomes never inputs.',
        forest='Fixed 300 trees, max depth 6, min leaf 10, seed 42; same parameters as preceding forest experiment.',
        priors='k=3 for existing rate fields only; new record counts remain counts; no side fill or missing flags.',
        dataset_sha256=hashlib.sha256((PROCESSED_DIR/'development_rolling_dataset.parquet').read_bytes()).hexdigest(),
        code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),module]},
        notes=['Observed UFC history starts in 2014; not full professional records.','No new holdout or post-2024 labels used.','Three paired candidate contrasts with run-specific Bonferroni intervals; prior research selection remains a limitation.','No live, paper or shadow model changes.'])
    (run/'protocol.json').write_text(json.dumps(protocol,indent=2));profiles.to_parquet(run/'record_profiles.parquet',index=False)
    cache={};frames=[];folds=[];selections=[]
    def evaluate(year):
        if year in cache:return cache[year]
        train=data.event_date<pd.Timestamp(year,1,1);test=data.event_date.dt.year==year
        assert data.loc[train,'event_date'].max()<data.loc[test,'event_date'].min()
        transformed=HistoryShrinkage(extended,3,fill_sides=False,indicators=False).fit(data.loc[train]).transform(data)
        out={}
        for name in NAMES:
            x=data[base] if name=='baseline' else transformed if name=='record_shrink3' else data[extended]
            model=SymmetricForest() if name=='record_forest' else SymmetricCandidate('symmetric_baseline')
            model.fit(x.loc[train],data.loc[train,'target']);out[name]=model.probability(x.loc[test])
            assert np.max(abs(out[name]+model.probability(-x.loc[test])-1))<1e-12
        cache[year]=out;print('Completed',year,flush=True);return out
    for year in range(2019,2025):
        prior=evaluate(year-1);out=evaluate(year)
        losses={name:metrics(data.loc[data.event_date.dt.year==year-1,'target'],p)['log_loss'] for name,p in prior.items()}
        selected=min(losses,key=lambda n:(losses[n],n));selections.append(dict(year=year,selected=selected,prior_year_losses=losses))
        for name,p in {**out,'nested_selection':out[selected]}.items():
            g=data.loc[data.event_date.dt.year==year,['fight_id','event_id','event_date','target','a_pre_observed_fights','b_pre_observed_fights']].copy()
            g['candidate']=name;g['year']=year;g['probability']=p;frames.append(g);folds.append(dict(candidate=name,year=year,**metrics(g.target,p)))
    pred=pd.concat(frames,ignore_index=True);reference=pred[pred.candidate=='baseline'].set_index('fight_id');summary=[]
    for name,g in pred.groupby('candidate'):
        q=reference.loc[g.fight_id,'probability'].to_numpy()
        summary.append(dict(candidate=name,**metrics(g.target,g.probability),**event_bootstrap(g,q,draws=10000),
            familywise_gain_interval=event_bootstrap(g,q,draws=10000,alpha=.05/3)['log_loss_gain_vs_baseline_95ci'] if name in NAMES and name!='baseline' else None))
    summary=sorted(summary,key=lambda x:x['log_loss'])
    pred.to_parquet(run/'chronological_predictions.parquet',index=False);pd.DataFrame(folds).to_csv(run/'fold_metrics.csv',index=False)
    (run/'candidate_summary.json').write_text(json.dumps(summary,indent=2));(run/'nested_selections.json').write_text(json.dumps(selections,indent=2))
    print(json.dumps(summary,indent=2));print('Saved:',run)

if __name__=='__main__':main()
