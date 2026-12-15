"""Development-only nested annual comparisons and current-model diagnostics."""
import hashlib,json
from importlib.metadata import version
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from ufc_predictor.config import PROCESSED_DIR,REPORT_DIR
from ufc_predictor.evaluation.research import CANDIDATES,SymmetricCandidate,design,metrics,event_bootstrap,calibration_table


def main():
    source=PROCESSED_DIR/'development_rolling_dataset.parquet'
    data=pd.read_parquet(source);data.event_date=pd.to_datetime(data.event_date)
    if data.event_date.max()>=pd.Timestamp('2025-01-01'):raise ValueError('Development audit must exclude 2025 onward')
    if data.fight_id.duplicated().any():raise ValueError('Duplicate fight IDs')
    base=json.loads((REPORT_DIR/'symmetric_summary.json').read_text())['features']
    matrices={name:design(data,base,name) for name in CANDIDATES}
    run=REPORT_DIR/'research'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');run.mkdir(parents=True)
    protocol=dict(versions={p:version(p) for p in ['numpy','pandas','scikit-learn']},script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),research_module_sha256=hashlib.sha256((Path(__file__).parents[1]/'src/ufc_predictor/evaluation/research.py').read_bytes()).hexdigest(),created_at=datetime.now(timezone.utc).isoformat(),dataset_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),candidates=list(CANDIDATES),outer_years=list(range(2019,2025)),selection='Choose candidate on previous calendar year only; refit on all earlier years for outer test.',notes=['All years are development data previously available to research; nested splits reduce within-run selection leakage but do not create a fresh untouched holdout.','Fixed candidates, no threshold/odds tuning. Original holdout and locked live predictions are not modified.','Missing numeric differences zero-imputed inside training; probabilities projected to exact swap complements.'])
    (run/'protocol.json').write_text(json.dumps(protocol,indent=2))
    frames=[];folds=[];selections=[]
    for year in range(2019,2025):
        train=data.event_date<pd.Timestamp(year,1,1);test=data.event_date.dt.year==year
        inner_train=data.event_date<pd.Timestamp(year-1,1,1);inner_test=data.event_date.dt.year==year-1
        if data.loc[train,'event_date'].max()>=data.loc[test,'event_date'].min():raise ValueError('Temporal overlap')
        inner_losses={}
        for name in CANDIDATES:
            x=matrices[name]
            inner=SymmetricCandidate(name).fit(x.loc[inner_train],data.loc[inner_train,'target'])
            inner_losses[name]=float(log_loss(data.loc[inner_test,'target'],inner.probability(x.loc[inner_test]),labels=[0,1]))
            model=SymmetricCandidate(name).fit(x.loc[train],data.loc[train,'target'])
            p=model.probability(x.loc[test]);reverse=model.probability(-x.loc[test])
            error=float(np.max(abs(p+reverse-1)))
            if error>1e-12:raise ValueError('Symmetry failure')
            f=data.loc[test,['fight_id','event_id','event_date','target','weight_class','a_pre_observed_fights','b_pre_observed_fights','a_pre_layoff_days','b_pre_layoff_days']].copy()
            f['probability']=p;f['candidate']=name;f['year']=year;frames.append(f)
            folds.append(dict(candidate=name,year=year,train_n=int(train.sum()),train_end=str(data.loc[train,'event_date'].max().date()),test_start=str(data.loc[test,'event_date'].min().date()),features=x.shape[1],max_swap_error=error,**metrics(f.target,p)))
        selected=min(inner_losses,key=lambda k:(inner_losses[k],k))
        selections.append(dict(outer_year=year,inner_validation_year=year-1,selected=selected,inner_losses=inner_losses))
        chosen=next(f for f in reversed(frames) if f.candidate.iloc[0]==selected and f.year.iloc[0]==year).copy()
        chosen['candidate']='nested_selection';frames.append(chosen)
        # A simple rating reference is evaluated on exactly the same bouts.
        elo=data.loc[test,'diff_pre_elo'].fillna(0).to_numpy();chosen=chosen.copy()
        chosen['candidate']='elo_reference';chosen['probability']=1/(1+10**(-elo/400));frames.append(chosen)
        print('Completed outer year',year,'selected',selected,flush=True)
    predictions=pd.concat(frames,ignore_index=True)
    baseline=predictions[predictions.candidate=='symmetric_baseline'].set_index('fight_id')
    summary=[]
    for name,g in predictions.groupby('candidate'):
        q=baseline.loc[g.fight_id,'probability'].to_numpy()
        summary.append(dict(candidate=name,**metrics(g.target,g.probability),**event_bootstrap(g,q)))
        calibration_table(g).to_csv(run/(name+'_calibration.csv'),index=False)
    summary=sorted(summary,key=lambda r:r['log_loss'])
    predictions.to_parquet(run/'chronological_predictions.parquet',index=False)
    pd.DataFrame(folds).to_csv(run/'fold_metrics.csv',index=False)
    (run/'candidate_summary.json').write_text(json.dumps(summary,indent=2))
    (run/'nested_selections.json').write_text(json.dumps(selections,indent=2))
    current=baseline.reset_index();current['minimum_history']=current[['a_pre_observed_fights','b_pre_observed_fights']].min(axis=1)
    current['experience_band']=pd.cut(current.minimum_history,[-1,0,2,7,np.inf],labels=['0 observed','1-2 observed','3-7 observed','8+ observed'])
    current['max_layoff']=current[['a_pre_layoff_days','b_pre_layoff_days']].max(axis=1)
    current['layoff_band']=pd.cut(current.max_layoff,[-1,90,180,365,np.inf],labels=['up to 90 days','91-180 days','181-365 days','over 365 days'])
    diagnostics=[]
    classes=["Women's Strawweight","Women's Flyweight","Women's Bantamweight","Women's Featherweight",'Light Heavyweight','Welterweight','Middleweight','Heavyweight','Lightweight','Featherweight','Bantamweight','Flyweight','Catch Weight']
    current['division']=current.weight_class.map(lambda text:next((c for c in classes if c in str(text)),str(text)))
    favorite=current.copy();favorite['probability']=np.maximum(current.probability,1-current.probability);favorite['target']=((current.probability>=.5)==current.target.astype(bool)).astype(int)
    calibration_table(favorite).to_csv(run/'current_model_favorite_calibration.csv',index=False)
    for field in ['year','division','experience_band','layoff_band']:
        for label,g in current.groupby(field,observed=True,dropna=False):diagnostics.append(dict(dimension=field,group=str(label),**metrics(g.target,g.probability),small_sample=len(g)<100))
    pd.DataFrame(diagnostics).to_csv(run/'current_model_subgroups.csv',index=False)
    calibration=calibration_table(current);counts=calibration.n.to_numpy();gap=(calibration.mean_probability-calibration.observed_win_rate).fillna(0).abs().to_numpy()
    ece=float(np.sum(counts*gap)/counts.sum())
    (run/'diagnostic_summary.json').write_text(json.dumps(dict(current_model='symmetric_baseline',ece10=ece,n=len(current),notes=['ECE depends on binning and sample sizes; not an independent future calibration result.','Observed history starts in 2014: zero observed fights does not necessarily mean career debut.','Subgroup findings are exploratory; small groups are unstable.']),indent=2))
    lines=['# Model diagnostics and chronological comparison','', 'Development-only, 2019–2024; no profitability or fresh-holdout claim.','', '| Candidate | Accuracy | Log loss | Brier | Gain vs baseline, event-bootstrap 95% interval |','|---|---:|---:|---:|---|']
    for row in summary:lines.append(f"| {row['candidate']} | {row['accuracy']:.1%} | {row['log_loss']:.4f} | {row['brier']:.4f} | {row['log_loss_gain_vs_baseline_95ci']} |")
    lines+=['',f'Current-model 10-bin calibration error: {ece:.4f}.','', 'Positive log-loss gain means improvement. Intervals describe these development predictions, not the whole model-selection process. No candidate is automatically promoted.','', 'Nested selection chooses on the previous year, never the outer test labels. Elo is a simple rating reference, not bookmaker odds. Historical odds with verified decision-time provenance are still needed for a defensible historical return comparison.']
    (run/'RESEARCH_REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summary,indent=2));print('Saved:',run)

if __name__=='__main__':main()
