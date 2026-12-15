"""2x2x2 fixed feature ablation on inspected chronological development data."""
import json,hashlib
from pathlib import Path
from datetime import datetime,timezone
from importlib.metadata import version
import numpy as np
import pandas as pd
from ufc_predictor.config import PROCESSED_DIR,REPORT_DIR
from ufc_predictor.features.shrinkage import HistoryShrinkage
from ufc_predictor.evaluation.research import SymmetricCandidate,metrics,event_bootstrap

CANDIDATES={
 'baseline':(0,False,False),
 'missing_flags_only':(0,False,True),
 'side_fill_only':(0,True,False),
 'side_fill_and_flags':(0,True,True),
 'shrink3_only':(3,False,False),
 'shrink3_and_flags':(3,False,True),
 'shrink3_and_side_fill':(3,True,False),
 'shrink3_side_fill_flags':(3,True,True)}
CONTRASTS=[('missing_flags_only','baseline','flags_with_original_missingness'),('side_fill_only','baseline','side_filling_without_shrinkage_or_flags'),('side_fill_and_flags','side_fill_only','flags_after_side_filling'),('shrink3_only','baseline','shrinkage_with_original_missingness'),('shrink3_and_side_fill','side_fill_only','shrinkage_after_side_filling'),('shrink3_side_fill_flags','side_fill_and_flags','shrinkage_after_side_filling_and_flags'),('shrink3_side_fill_flags','shrink3_and_side_fill','flags_after_shrinkage_and_side_filling'),('shrink3_side_fill_flags','baseline','combined_treatment')]


def main():
    path=PROCESSED_DIR/'development_rolling_dataset.parquet';data=pd.read_parquet(path);data.event_date=pd.to_datetime(data.event_date)
    if data.event_date.max()>=pd.Timestamp('2025-01-01') or data.fight_id.duplicated().any():raise ValueError('Invalid development cutoff/keys')
    base=json.loads((REPORT_DIR/'symmetric_summary.json').read_text())['features']
    run=REPORT_DIR/'research'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');run.mkdir(parents=True)
    scripts=[Path(__file__),Path(__file__).parents[1]/'src/ufc_predictor/features/shrinkage.py']
    protocol=dict(created_at=datetime.now(timezone.utc).isoformat(),experiment='missingness_shrinkage_factorial_ablation',factors=['shrinkage k0/k3','preserve original missing differences / fill sides with training common prior','odd missingness flags absent/present'],candidates=CANDIDATES,contrasts=CONTRASTS,versions={p:version(p) for p in ['numpy','pandas','scikit-learn']},code_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in scripts},dataset_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),notes=['All treatment priors and preprocessing fit inside earlier-year training folds.','Same 2019-2024 development bouts across all candidates; already inspected data, not fresh holdout.','Paired 95% event-bootstrap intervals plus nominal Bonferroni-adjusted percentile intervals for eight fixed contrasts (10000 draws); neither accounts for all prior research choices or creates fresh-holdout evidence.','Factorial contrasts isolate specified implementation changes, not causal fighter effects.','Nested selection uses the preceding year only. No live model, original holdout, paper cohort, wagering, odds requests or deployment changes.'])
    (run/'protocol.json').write_text(json.dumps(protocol,indent=2));cache={};frames=[];folds=[];selections=[]
    def predict(year,name):
        key=(year,name)
        if key in cache:return cache[key]
        train=data.event_date<pd.Timestamp(year,1,1);test=data.event_date.dt.year==year
        if data.loc[train,'event_date'].max()>=data.loc[test,'event_date'].min():raise ValueError('Temporal overlap')
        if name=='baseline':x=data[base]
        else:
            strength,fill,flags=CANDIDATES[name];transform=HistoryShrinkage(base,strength,fill_sides=fill,indicators=flags).fit(data.loc[train]);x=transform.transform(data)
        model=SymmetricCandidate('symmetric_baseline').fit(x.loc[train],data.loc[train,'target']);p=model.probability(x.loc[test])
        if np.max(abs(p+model.probability(-x.loc[test])-1))>1e-12:raise ValueError('Symmetry broken')
        cache[key]=p;return p
    for year in range(2019,2025):
        losses={}
        for name in CANDIDATES:
            losses[name]=metrics(data.loc[data.event_date.dt.year==year-1,'target'],predict(year-1,name))['log_loss']
            p=predict(year,name);f=data.loc[data.event_date.dt.year==year,['fight_id','event_id','event_date','target']].copy();f['candidate']=name;f['year']=year;f['probability']=p;frames.append(f);folds.append(dict(candidate=name,year=year,**metrics(f.target,p)))
        selected=min(losses,key=lambda k:(losses[k],k));selections.append(dict(outer_year=year,selected=selected,prior_year_log_losses=losses))
        f=next(f for f in reversed(frames) if f.candidate.iloc[0]==selected and f.year.iloc[0]==year).copy();f['candidate']='nested_selection';frames.append(f)
        print('Completed',year,'selected',selected,flush=True)
    pred=pd.concat(frames,ignore_index=True);baseline=pred[pred.candidate=='baseline'].set_index('fight_id');summary=[]
    for name,g in pred.groupby('candidate'):summary.append(dict(candidate=name,**metrics(g.target,g.probability),**event_bootstrap(g,baseline.loc[g.fight_id,'probability'].to_numpy())))
    contrasts=[]
    for treatment,reference,label in CONTRASTS:
        g=pred[pred.candidate==treatment];ref=pred[pred.candidate==reference].set_index('fight_id').loc[g.fight_id,'probability'].to_numpy()
        gain=metrics(g.target,ref)['log_loss']-metrics(g.target,g.probability)['log_loss']
        interval=event_bootstrap(g,ref)['log_loss_gain_vs_baseline_95ci']
        corrected=event_bootstrap(g,ref,draws=10000,alpha=.05/len(CONTRASTS))['log_loss_gain_vs_baseline_95ci']
        contrasts.append(dict(contrast=label,treatment=treatment,reference=reference,log_loss_gain=gain,unadjusted_event_bootstrap_gain_95ci=interval,bonferroni_nominal_family_95ci=corrected))
    summary=sorted(summary,key=lambda r:r['log_loss']);pred.to_parquet(run/'chronological_predictions.parquet',index=False);pd.DataFrame(folds).to_csv(run/'fold_metrics.csv',index=False)
    for name,value in [('candidate_summary.json',summary),('paired_contrasts.json',contrasts),('nested_selections.json',selections)]:(run/name).write_text(json.dumps(value,indent=2))
    print(json.dumps(summary,indent=2));print('Contrasts:',json.dumps(contrasts,indent=2));print('Saved:',run)

if __name__=='__main__':main()
