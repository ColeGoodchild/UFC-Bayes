import json,joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,log_loss,brier_score_loss,roc_auc_score
from ufc_predictor.config import PROCESSED_DIR,REPORT_DIR,MODEL_DIR
from ufc_predictor.models.symmetric import build_symmetric_model,fit_symmetric


def main():
    d=pd.read_parquet(PROCESSED_DIR/'development_rolling_dataset.parquet');d.event_date=pd.to_datetime(d.event_date)
    assert d.event_date.max()<pd.Timestamp('2025-01-01')
    original=json.loads((REPORT_DIR/'rolling_config.json').read_text())['feature_sets']['baseline_plus_age']
    features=[c for c in original if c.startswith('diff_')]
    frames=[];max_error=0
    for year in range(2019,2025):
        train=d[d.event_date<pd.Timestamp(year,1,1)];test=d[d.event_date.dt.year==year]
        model=fit_symmetric(build_symmetric_model(),train[features],train.target)
        p=model.predict_proba(test[features])[:,1];r=model.predict_proba(-test[features])[:,1]
        max_error=max(max_error,float(np.max(abs(p+r-1))))
        f=test[['fight_id','event_id','target']].copy();f['year']=year;f['probability']=p;frames.append(f)
    pred=pd.concat(frames,ignore_index=True)
    prior=pd.read_parquet(REPORT_DIR/'rolling_validation_predictions.parquet');prior=prior[prior.experiment=='baseline_plus_age'][['fight_id','probability']].rename(columns={'probability':'original_p'})
    paired=pred.merge(prior,on='fight_id',validate='one_to_one');y=paired.target.to_numpy();p=paired.probability.to_numpy();q=paired.original_p.to_numpy()
    loss=lambda z:-(y*np.log(z)+(1-y)*np.log(1-z))
    ev=pd.DataFrame({'event':paired.event_id,'n':1,'gain':loss(q)-loss(p)}).groupby('event').sum().to_numpy()
    draws=ev[np.random.default_rng(42).integers(0,len(ev),size=(2000,len(ev)))].sum(axis=1)
    summary=dict(n=len(pred),features=features,accuracy=accuracy_score(y,p>=.5),log_loss=log_loss(y,p),brier=brier_score_loss(y,p),auc=roc_auc_score(y,p),max_swap_complement_error=max_error,logloss_reduction_vs_original_ci=np.quantile(draws[:,1]/draws[:,0],[.025,.975]).tolist(),notes=['Development-only evaluation 2019–2024. Already scored holdout not reevaluated.','Difference features only; same-for-both context and individual ages excluded.','Zero imputation, no centering, no intercept; p(x)+p(-x)=1 by construction.','This changes the model; old holdout metrics do not transfer to this candidate.','Production training limited to pre-2025 here, keeping original frozen benchmark available.'])
    if max_error>1e-12:raise AssertionError('Symmetry violated')
    model=fit_symmetric(build_symmetric_model(),d[features],d.target)
    joblib.dump(dict(model=model,feature_columns=features,train_end='2024-12-31'),MODEL_DIR/'symmetric_age_logistic.joblib')
    pred.to_parquet(REPORT_DIR/'symmetric_validation_predictions.parquet',index=False)
    (REPORT_DIR/'symmetric_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
