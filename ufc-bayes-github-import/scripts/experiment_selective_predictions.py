"""Fixed eligibility, record percentage and confidence diagnostics; no ROI claims."""
import json,hashlib
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
from ufc_predictor.config import PROCESSED_DIR,REPORT_DIR
from ufc_predictor.features.records import build_record_snapshots,add_record_differences,add_record_percentages,RECORD_FIELDS,PERCENTAGE_FIELDS
from ufc_predictor.features.shrinkage import HistoryShrinkage
from ufc_predictor.evaluation.research import SymmetricCandidate,metrics,event_bootstrap
from ufc_predictor.evaluation.forest_research import SymmetricForest
from ufc_predictor.evaluation.selective import eligible_history,selection_summary

NAMES=['baseline','shrink3_only','streak_percentage_logistic','streak_percentage_forest']


def main():
    data=pd.read_parquet(PROCESSED_DIR/'development_rolling_dataset.parquet');data.event_date=pd.to_datetime(data.event_date)
    if data.event_date.max()>=pd.Timestamp('2025-01-01'):raise ValueError('Development-only cutoff')
    fights=pd.read_parquet(PROCESSED_DIR/'fights.parquet');fights=fights[pd.to_datetime(fights.event_date)<pd.Timestamp('2025-01-01')]
    data=add_record_percentages(add_record_differences(data,build_record_snapshots(fights)))
    base=json.loads((REPORT_DIR/'symmetric_summary.json').read_text())['features']
    # Streaks already existed as record features; isolate the requested rates and streaks.
    extra=['diff_'+f for f in RECORD_FIELDS[:3]]+['diff_'+f for f in PERCENTAGE_FIELDS]
    extended=base+extra;eligible=eligible_history(data)
    run=REPORT_DIR/'research'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');run.mkdir(parents=True)
    protocol=dict(experiment='minimum_two_prior_bouts_and_finish_percentages',created_at=datetime.now(timezone.utc).isoformat(),
        candidates=NAMES,training_variants=['all_history','eligible_only'],outer_years=list(range(2019,2025)),
        eligibility='Both sides have at least two observed UFC bouts before the event; unknown history fails eligibility.',
        coverage_caveat='Coverage begins in 2014; not every full-career prior bout is observed.',
        percentages=PERCENTAGE_FIELDS,streak_definition='Consecutive decisive W/L results; draws/NC ignored.',
        confidence_thresholds=[.5,.6,.65,.7,.75,.8],threshold_status='Fixed descriptive coverage curve; no best threshold selected for profitability or prospective promotion.',
        training='Compare all earlier rows versus only earlier eligible rows; all preprocessing inside folds.',
        dataset_sha256=hashlib.sha256((PROCESSED_DIR/'development_rolling_dataset.parquet').read_bytes()).hexdigest(),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        notes=['Development data already inspected; no new holdout or post-2024 label use.',
        'Existing baseline/shrinkage models and original October 10 paper/shadow protocols remain frozen.',
        'No historical price coverage: selective accuracy is not betting ROI; no confidence threshold is promoted.',
        'Seven eligible-set contrasts against all-history baseline; run-specific Bonferroni bootstrap intervals.'])
    (run/'protocol.json').write_text(json.dumps(protocol,indent=2));frames=[];folds=[]
    for year in range(2019,2025):
        test=data.event_date.dt.year==year
        for training in ['all_history','eligible_only']:
            train=data.event_date<pd.Timestamp(year,1,1)
            if training=='eligible_only':train &=eligible
            assert data.loc[train,'event_date'].max()<data.loc[test,'event_date'].min()
            shrunk=HistoryShrinkage(base,3,fill_sides=False,indicators=False).fit(data.loc[train]).transform(data)
            for name in NAMES:
                x=shrunk if name=='shrink3_only' else data[extended] if name.startswith('streak_percentage') else data[base]
                model=SymmetricForest() if name.endswith('forest') else SymmetricCandidate('symmetric_baseline')
                model.fit(x.loc[train],data.loc[train,'target']);p=model.probability(x.loc[test])
                assert np.max(abs(p+model.probability(-x.loc[test])-1))<1e-12
                g=data.loc[test,['fight_id','event_id','event_date','target','a_pre_observed_fights','b_pre_observed_fights']].copy()
                g['candidate']=name;g['training']=training;g['year']=year;g['probability']=p;frames.append(g)
                for population,mask in [('all_fights',pd.Series(True,index=g.index)),('both_two_plus',eligible_history(g))]:
                    folds.append(dict(candidate=name,training=training,year=year,population=population,**metrics(g.loc[mask,'target'],g.loc[mask,'probability'])))
        print('Completed',year,flush=True)
    pred=pd.concat(frames,ignore_index=True)
    reference=pred[(pred.candidate=='baseline')&(pred.training=='all_history')].set_index('fight_id')
    summaries=[]
    for (name,training),g in pred.groupby(['candidate','training']):
        for population,mask in [('all_fights',pd.Series(True,index=g.index)),('both_two_plus',eligible_history(g))]:
            selected=g[mask];q=reference.loc[selected.fight_id,'probability'].to_numpy()
            summaries.append(dict(candidate=name,training=training,population=population,coverage=len(selected)/len(g),
                **metrics(selected.target,selected.probability),**event_bootstrap(selected,q,draws=10000),
                familywise_gain_interval=event_bootstrap(selected,q,draws=10000,alpha=.05/7)['log_loss_gain_vs_baseline_95ci'] if population=='both_two_plus' and (name,training)!=('baseline','all_history') else None))
    pred.to_parquet(run/'chronological_predictions.parquet',index=False)
    selection_summary(pred).to_csv(run/'confidence_coverage.csv',index=False)
    pd.DataFrame(folds).to_csv(run/'fold_metrics.csv',index=False)
    (run/'candidate_summary.json').write_text(json.dumps(summaries,indent=2))
    print(pd.DataFrame(summaries)[['candidate','training','population','n','accuracy','log_loss']].to_string(index=False));print('Saved:',run)

if __name__=='__main__':main()
