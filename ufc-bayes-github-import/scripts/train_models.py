"""Fixed-parameter walk-forward validation; 2025+ remains unscored."""
import json
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, log_loss, roc_auc_score
from ufc_predictor.config import PROCESSED_DIR, REPORT_DIR
from ufc_predictor.models.baselines import build_models


def metrics(y,p):
    return dict(accuracy=float(accuracy_score(y,p>=.5)),balanced_accuracy=float(balanced_accuracy_score(y,p>=.5)),roc_auc=float(roc_auc_score(y,p)),log_loss=float(log_loss(y,p,labels=[0,1])),brier=float(brier_score_loss(y,p)))


def main():
    data=pd.read_parquet(PROCESSED_DIR/'matchup_dataset.parquet')
    data.event_date=pd.to_datetime(data.event_date)
    features=json.loads((REPORT_DIR/'feature_quality.json').read_text())['feature_columns']
    assert not {'target','winner','method','duration_seconds','finish_round','finish_time_seconds','fight_id','event_id','event_date'}.intersection(features)
    models=build_models();predictions=[];folds=[]
    for year in range(2019,2025):
        train=data[data.event_date<pd.Timestamp(year,1,1)]
        test=data[(data.event_date>=pd.Timestamp(year,1,1))&(data.event_date<pd.Timestamp(year+1,1,1))]
        assert train.event_date.max()<test.event_date.min()
        assert set(train.event_id).isdisjoint(test.event_id)
        probs={'neutral_50pct':np.full(len(test),.5),'corner_prior':np.full(len(test),train.target.mean()),'elo':1/(1+10**((test.b_pre_elo.to_numpy()-test.a_pre_elo.to_numpy())/400))}
        for name,model in models.items():
            fitted=clone(model).fit(train[features],train.target)
            probs[name]=fitted.predict_proba(test[features])[:,1]
        for name,p in probs.items():
            folds.append(dict(model=name,year=year,n_train=len(train),n_test=len(test),**metrics(test.target.to_numpy(),p)))
            frame=test[['fight_id','event_id','event_date','target','a_pre_observed_fights','b_pre_observed_fights']].copy()
            frame['model']=name;frame['probability_a']=p;frame['validation_year']=year
            predictions.append(frame)
        print(f'Completed {year}: {len(train)} train, {len(test)} validation fights',flush=True)
    pred=pd.concat(predictions,ignore_index=True);summaries=[]
    for name,g in pred.groupby('model'):
        y=g.target.to_numpy();p=g.probability_a.to_numpy()
        loss=-(y*np.log(np.clip(p,1e-15,1-1e-15))+(1-y)*np.log(np.clip(1-p,1e-15,1-1e-15)))
        totals=pd.DataFrame({'event':g.event_id.to_numpy(),'n':1,'correct':(y==(p>=.5)).astype(int),'loss':loss}).groupby('event').sum().to_numpy()
        draws=totals[np.random.default_rng(42).integers(0,len(totals),size=(1000,len(totals)))].sum(axis=1)
        ac=np.quantile(draws[:,1]/draws[:,0],[.025,.975]);ll=np.quantile(draws[:,2]/draws[:,0],[.025,.975])
        experienced=g[(g.a_pre_observed_fights>0)&(g.b_pre_observed_fights>0)]
        summaries.append(dict(model=name,n=len(g),**metrics(y,p),accuracy_ci_low=float(ac[0]),accuracy_ci_high=float(ac[1]),log_loss_ci_low=float(ll[0]),log_loss_ci_high=float(ll[1]),experienced_n=len(experienced),experienced_accuracy=float(accuracy_score(experienced.target,experienced.probability_a>=.5))))
    summary=pd.DataFrame(summaries).sort_values('log_loss')
    pd.DataFrame(folds).to_csv(REPORT_DIR/'baseline_folds.csv',index=False)
    summary.to_csv(REPORT_DIR/'baseline_summary.csv',index=False)
    pred.to_parquet(REPORT_DIR/'validation_predictions.parquet',index=False)
    config=dict(validation_years=list(range(2019,2025)),holdout_start='2025-01-01',holdout_rows=int((data.event_date>=pd.Timestamp('2025-01-01')).sum()),features=features,models=list(models),seed=42,bootstrap_event_samples=1000,limitations=['Annual retraining; histories update from earlier events during each validation year.','No odds: favorite baseline, market edge and ROI unavailable.','Fixed parameters; no calibration or hyperparameter search.','Final holdout not scored.','A/B ordering may carry selection bias; corner_prior measures its baseline.'])
    (REPORT_DIR/'baseline_config.json').write_text(json.dumps(config,indent=2))
    print(summary.to_string(index=False))

if __name__=='__main__': main()
