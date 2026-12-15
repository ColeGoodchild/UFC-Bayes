"""Pre-2025 opponent-adjustment and odd calibration experiment; no promotion."""
import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
from ufc_predictor.config import PROCESSED_DIR,REPORT_DIR
from ufc_predictor.features.opponent_adjusted import build_opponent_adjusted,add_adjusted_differences
from ufc_predictor.evaluation.research import SymmetricCandidate,metrics,event_bootstrap,calibration_table
from ufc_predictor.evaluation.odd_calibration import OddCalibrator


def main():
    data=pd.read_parquet(PROCESSED_DIR/'development_rolling_dataset.parquet');data.event_date=pd.to_datetime(data.event_date)
    if data.event_date.max()>=pd.Timestamp('2025-01-01'):raise ValueError('Development only; refuse post-2024 data')
    fights=pd.read_parquet(PROCESSED_DIR/'fights.parquet');fights=fights[pd.to_datetime(fights.event_date)<'2025-01-01']
    stats=pd.read_parquet(PROCESSED_DIR/'fight_stats.parquet');stats=stats[stats.fight_id.isin(fights.fight_id)]
    profiles=build_opponent_adjusted(fights,stats);data=add_adjusted_differences(data,profiles)
    if len(data)!=5282 or data.fight_id.duplicated().any():raise ValueError('Development row coverage changed; review required')
    base=json.loads((REPORT_DIR/'symmetric_summary.json').read_text())['features'];extra=[c for c in data if c.startswith('diff_pre_adjusted_') or c in ['diff_pre_opponent_elo_mean','diff_pre_win_opponent_elo_mean']]
    matrices={'baseline':data[base],'adjusted':data[base+extra]}
    run=REPORT_DIR/'research'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');run.mkdir(parents=True)
    modules=[Path(__file__),Path(__file__).parents[1]/'src/ufc_predictor/features/opponent_adjusted.py',Path(__file__).parents[1]/'src/ufc_predictor/evaluation/odd_calibration.py']
    protocol=dict(created_at=datetime.now(timezone.utc).isoformat(),experiment='opponent_adjustment_and_odd_calibration',versions={p:version(p) for p in ['numpy','pandas','scikit-learn','scipy']},code_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in modules},data_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [PROCESSED_DIR/'development_rolling_dataset.parquet',PROCESSED_DIR/'fights.parquet',PROCESSED_DIR/'fight_stats.parquet']},new_features=extra,opponent_baseline_min_minutes=15,calibration='Fit nonnegative logit slope on preceding-year out-of-time predictions only; no intercept, slope bounds 0..3 and penalty .001 toward 1 fixed before evaluation.',notes=['All comparisons are exploratory development 2019-2024, not fresh holdout or return evidence.','Opponent references freeze at the historical encounter; current/future career aggregates excluded. All same-day updates deferred.','Underlying model refitted before outer year after calibration fitted on earlier-model preceding-year predictions; calibration transfer after refit is evaluated out of time.','Nested selection evaluates prior-year candidates with calibration learned on the year before that prior year. Outer labels never used for fitting or selection.','No live model, paper strategy, original holdout, cloud or billing changes.'])
    (run/'protocol.json').write_text(json.dumps(protocol,indent=2));profiles.to_parquet(run/'opponent_adjusted_profiles.parquet',index=False)
    cache={};slopes={}
    def probability(year,kind,calibrated):
        key=(year,kind)
        if key not in cache:
            train=data.event_date<pd.Timestamp(year,1,1);test=data.event_date.dt.year==year
            if data.loc[train,'event_date'].max()>=data.loc[test,'event_date'].min():raise ValueError('Temporal overlap')
            model=SymmetricCandidate('symmetric_baseline').fit(matrices[kind].loc[train],data.loc[train,'target'])
            p=model.probability(matrices[kind].loc[test]);reverse=model.probability(-matrices[kind].loc[test])
            if np.max(abs(p+reverse-1))>1e-12:raise ValueError('Swap inconsistency')
            cache[key]=p
        p=cache[key]
        if calibrated:
            previous=probability(year-1,kind,False)
            cal=OddCalibrator().fit(previous,data.loc[data.event_date.dt.year==year-1,'target'])
            q=cal.predict(p)
            if np.max(abs(q+cal.predict(1-p)-1))>1e-10:raise ValueError('Calibration broke symmetry')
            slopes[(year,kind)]=cal.slope_;return q
        return p
    candidates=['baseline_raw','baseline_calibrated','adjusted_raw','adjusted_calibrated'];frames=[];folds=[];selections=[]
    for year in range(2019,2025):
        losses={}
        for candidate in candidates:
            kind,method=candidate.split('_');calibrated=method=='calibrated'
            prior=probability(year-1,kind,calibrated)
            losses[candidate]=metrics(data.loc[data.event_date.dt.year==year-1,'target'],prior)['log_loss']
            p=probability(year,kind,calibrated);f=data.loc[data.event_date.dt.year==year,['fight_id','event_id','event_date','target']].copy();f['probability']=p;f['candidate']=candidate;f['year']=year;frames.append(f)
            folds.append(dict(candidate=candidate,year=year,calibration_year=year-1 if calibrated else None,calibration_slope=slopes.get((year,kind)) if calibrated else None,features=matrices[kind].shape[1],**metrics(f.target,p)))
        selected=min(losses,key=lambda k:(losses[k],k));selections.append(dict(outer_year=year,selection_validation_year=year-1,selected=selected,selection_log_losses=losses))
        f=next(f for f in reversed(frames) if f.candidate.iloc[0]==selected and f.year.iloc[0]==year).copy();f['candidate']='nested_selection';frames.append(f)
        print('Completed',year,'selected',selected,flush=True)
    pred=pd.concat(frames,ignore_index=True);baseline=pred[pred.candidate=='baseline_raw'].set_index('fight_id');summaries=[]
    for candidate,g in pred.groupby('candidate'):
        summaries.append(dict(candidate=candidate,**metrics(g.target,g.probability),**event_bootstrap(g,baseline.loc[g.fight_id,'probability'].to_numpy())))
        favorite=g.copy();favorite['target']=((g.probability>=.5)==g.target.astype(bool)).astype(int);favorite['probability']=np.maximum(g.probability,1-g.probability)
        calibration_table(favorite).to_csv(run/(candidate+'_favorite_calibration.csv'),index=False)
    summaries=sorted(summaries,key=lambda r:r['log_loss']);pred.to_parquet(run/'chronological_predictions.parquet',index=False);pd.DataFrame(folds).to_csv(run/'fold_metrics.csv',index=False)
    (run/'candidate_summary.json').write_text(json.dumps(summaries,indent=2));(run/'nested_selections.json').write_text(json.dumps(selections,indent=2))
    missing=data[extra].isna().mean().rename('missing_fraction').reset_index().rename(columns={'index':'feature'});missing.to_csv(run/'adjusted_feature_missingness.csv',index=False)
    print(json.dumps(summaries,indent=2));print('Saved:',run)

if __name__=='__main__':main()
