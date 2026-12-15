"""Controlled forest/nonlinear comparisons; development years only, no promotion."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from ufc_predictor.config import PROCESSED_DIR, REPORT_DIR
from ufc_predictor.evaluation.research import SymmetricCandidate, metrics, event_bootstrap
from ufc_predictor.evaluation.forest_research import SymmetricForest, forest_design, reverse_design, nonlinear_design
from ufc_predictor.features.shrinkage import HistoryShrinkage

NAMES = ['baseline', 'shrink3_only', 'forest_base', 'forest_context', 'logistic_nonlinear', 'equal_logistic_forest']


def main():
    data = pd.read_parquet(PROCESSED_DIR / 'development_rolling_dataset.parquet')
    data.event_date = pd.to_datetime(data.event_date)
    if data.event_date.max() >= pd.Timestamp('2025-01-01'):
        raise ValueError('Development-only cutoff violated')
    base = json.loads((REPORT_DIR / 'symmetric_summary.json').read_text())['features']
    run = REPORT_DIR / 'research' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run.mkdir(parents=True)
    module = Path(__file__).parents[1] / 'src/ufc_predictor/evaluation/forest_research.py'
    protocol = dict(experiment='updated_symmetric_forest_and_absolute_context', created_at=datetime.now(timezone.utc).isoformat(),
        candidates=NAMES, outer_years=list(range(2019, 2025)),
        forest='300 trees, depth 6, leaf minimum 10, sqrt features, seed 42; no hyperparameter search',
        context='Both-side mean historical features, mean age, minimum observed history, scheduled rounds and title status; invariant on swapping.',
        nonlinear='Age-squared difference, log1p layoff difference, log1p history difference; all odd.',
        ensemble='Fixed equal arithmetic probability average of current logistic and context forest',
        nested='Previous-year log loss selects the following year candidate, using separate chronological fits',
        dataset_sha256=hashlib.sha256((PROCESSED_DIR / 'development_rolling_dataset.parquet').read_bytes()).hexdigest(),
        code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),module]},
        notes=['No post-2024 labels or odds used; earlier development years already inspected.',
               'Fit and preprocessing only on prior dates; exact swap complementarity projected for forests.',
               'Five nonbaseline paired contrasts: report unadjusted and Bonferroni familywise 95% percentile bootstrap intervals.',
               'Exploratory only; no change to live model, shadow protocol or frozen paper strategy.'])
    (run/'protocol.json').write_text(json.dumps(protocol,indent=2))
    frames=[];folds=[];selections=[];cache={}
    def evaluate(year):
        if year in cache:return cache[year]
        train=data.event_date<pd.Timestamp(year,1,1);test=data.event_date.dt.year==year
        assert data.loc[train,'event_date'].max()<data.loc[test,'event_date'].min()
        predictions={}
        x=data[base];lr=SymmetricCandidate('symmetric_baseline').fit(x.loc[train],data.loc[train,'target'])
        predictions['baseline']=lr.probability(x.loc[test])
        transform=HistoryShrinkage(base,3,fill_sides=False,indicators=False).fit(data.loc[train])
        shrunk=transform.transform(data)
        predictions['shrink3_only']=SymmetricCandidate('symmetric_baseline').fit(shrunk.loc[train],data.loc[train,'target']).probability(shrunk.loc[test])
        for name,context in [('forest_base',False),('forest_context',True)]:
            x=forest_design(data,base,context);rf=SymmetricForest().fit(x.loc[train],data.loc[train,'target'])
            predictions[name]=rf.probability(x.loc[test])
            assert np.max(abs(predictions[name]+rf.probability(reverse_design(x.loc[test]))-1))<1e-12
        x=nonlinear_design(data,base)
        predictions['logistic_nonlinear']=SymmetricCandidate('symmetric_baseline').fit(x.loc[train],data.loc[train,'target']).probability(x.loc[test])
        predictions['equal_logistic_forest']=.5*(predictions['baseline']+predictions['forest_context'])
        cache[year]=predictions
        print('Completed chronological fold',year,flush=True)
        return predictions
    for year in range(2019,2025):
        prior=evaluate(year-1);current=evaluate(year)
        losses={n:metrics(data.loc[data.event_date.dt.year==year-1,'target'],p)['log_loss'] for n,p in prior.items()}
        selected=min(losses,key=lambda n:(losses[n],n))
        selections.append(dict(year=year,selected=selected,prior_year_losses=losses))
        for name,p in {**current,'nested_selection':current[selected]}.items():
            f=data.loc[data.event_date.dt.year==year,['fight_id','event_id','event_date','target','a_pre_observed_fights','b_pre_observed_fights']].copy()
            f['candidate']=name;f['year']=year;f['probability']=p;frames.append(f)
            folds.append(dict(candidate=name,year=year,**metrics(f.target,p)))
    pred=pd.concat(frames,ignore_index=True)
    baseline=pred[pred.candidate=='baseline'].set_index('fight_id');summary=[];groups=[]
    for name,g in pred.groupby('candidate'):
        reference=baseline.loc[g.fight_id,'probability'].to_numpy()
        summary.append(dict(candidate=name,**metrics(g.target,g.probability),**event_bootstrap(g,reference,draws=10000),
            familywise_gain_interval=event_bootstrap(g,reference,draws=10000,alpha=.05/5)['log_loss_gain_vs_baseline_95ci'] if name in NAMES and name!='baseline' else None))
        minimum=g[['a_pre_observed_fights','b_pre_observed_fights']].min(axis=1)
        for label,mask in [('minimum_history_0_to_1',minimum<2),('minimum_history_2_plus',minimum>=2)]:
            groups.append(dict(candidate=name,group=label,coverage=float(mask.mean()),**metrics(g.loc[mask,'target'],g.loc[mask,'probability'])))
    pred.to_parquet(run/'chronological_predictions.parquet',index=False)
    pd.DataFrame(folds).to_csv(run/'fold_metrics.csv',index=False)
    pd.DataFrame(groups).to_csv(run/'experience_metrics.csv',index=False)
    (run/'nested_selections.json').write_text(json.dumps(selections,indent=2))
    summary=sorted(summary,key=lambda x:x['log_loss'])
    (run/'candidate_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2));print('Saved:',run)

if __name__=='__main__':main()
