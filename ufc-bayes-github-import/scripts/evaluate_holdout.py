"""One-time frozen candidate evaluation; refuse to overwrite its results."""
import json
import hashlib
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score,log_loss,brier_score_loss,roc_auc_score
from ufc_predictor.config import PROCESSED_DIR,REPORT_DIR,MODEL_DIR
from ufc_predictor.features.asof import build_snapshots,build_matchups
from ufc_predictor.models.baselines import build_models


def main():
    if (REPORT_DIR/'final_holdout.json').exists():raise SystemExit('Holdout already evaluated; results will not be overwritten.')
    features=json.loads((REPORT_DIR/'rolling_config.json').read_text())['feature_sets']['baseline_plus_age']
    fights=pd.read_parquet(PROCESSED_DIR/'fights.parquet');stats=pd.read_parquet(PROCESSED_DIR/'fight_stats.parquet')
    data=build_matchups(fights,build_snapshots(fights,stats));data.event_date=pd.to_datetime(data.event_date)
    dob=pd.to_datetime(pd.read_parquet(PROCESSED_DIR/'fighter_attributes.parquet').set_index('fighter_id').dob,errors='coerce')
    for side in ('a','b'):data[f'{side}_age']=(data.event_date-data[f'fighter_{side}_id'].map(dob)).dt.days/365.2425
    data['diff_age']=data.a_age-data.b_age
    train=data[data.event_date<'2025-01-01'];test=data[data.event_date>='2025-01-01']
    assert train.event_date.max()<test.event_date.min()
    assert set(train.event_id).isdisjoint(test.event_id)
    model=clone(build_models()['logistic_regression']).fit(train[features],train.target)
    p=model.predict_proba(test[features])[:,1];y=test.target.to_numpy()
    q=np.full(len(test),train.target.mean())
    loss=lambda z:-(y*np.log(np.clip(z,1e-15,1-1e-15))+(1-y)*np.log(np.clip(1-z,1e-15,1-1e-15)))
    events=pd.DataFrame({'event':test.event_id,'n':1,'correct':(y==(p>=.5)).astype(int),'loss':loss(p),'accuracy_gain':(y==(p>=.5)).astype(int)-(y==(q>=.5)).astype(int),'loss_gain':loss(q)-loss(p)}).groupby('event').sum().to_numpy()
    draws=events[np.random.default_rng(42).integers(0,len(events),size=(5000,len(events)))].sum(axis=1)
    cis={name:np.quantile(draws[:,i]/draws[:,0],[.025,.975]).tolist() for i,name in [(1,'accuracy'),(2,'log_loss'),(3,'accuracy_gain'),(4,'log_loss_reduction')]}
    result=dict(candidate='Uncalibrated Logistic Regression; baseline29 plus A age/B age/age difference',features=features,n_train=len(train),n_holdout=len(test),events=int(test.event_id.nunique()),start=str(test.event_date.min().date()),end=str(test.event_date.max().date()),accuracy=accuracy_score(y,p>=.5),log_loss=log_loss(y,p),brier=brier_score_loss(y,p),auc=roc_auc_score(y,p),corner_prior=dict(p_a=float(q[0]),accuracy=accuracy_score(y,q>=.5),log_loss=log_loss(y,q),brier=brier_score_loss(y,q)),event_bootstrap_95ci=cis,notes=['Candidate and features frozen before holdout scoring; model fitted on pre-2025 data only.','Historical inputs update using earlier events, including earlier holdout events; model is not refit during holdout.','Results cannot be used for another tuning round while claiming this period remains untouched.','Current recorded DOB used under invariant DOB assumption; source results may incorporate retrospective corrections.','No odds, ROI, favorite comparison or profitability claim.'])
    frame=test[['fight_id','event_id','event_date','target']].copy();frame['p_a']=p;frame['corner_prior_p_a']=q
    frame.to_parquet(REPORT_DIR/'final_holdout_predictions.parquet',index=False)
    joblib.dump(dict(model=model,feature_columns=features,train_end='2024-12-31'),MODEL_DIR/'frozen_age_logistic.joblib')
    result['model_sha256']=hashlib.sha256((MODEL_DIR/'frozen_age_logistic.joblib').read_bytes()).hexdigest()
    (REPORT_DIR/'final_holdout.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ['features','notes','model_sha256']},indent=2))

if __name__=='__main__':main()
