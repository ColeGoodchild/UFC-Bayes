"""Validation-only coverage, feature redundancy and controlled ablations."""
import json
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score,log_loss,roc_auc_score
from ufc_predictor.config import PROCESSED_DIR,REPORT_DIR
from ufc_predictor.models.baselines import build_models


def main():
    data=pd.read_parquet(PROCESSED_DIR/'matchup_dataset.parquet');data.event_date=pd.to_datetime(data.event_date)
    # No final-holdout rows enter any analysis or experiment below.
    data=data[data.event_date<'2025-01-01'].copy()
    features=json.loads((REPORT_DIR/'feature_quality.json').read_text())['feature_columns']
    folds=pd.read_csv(REPORT_DIR/'baseline_folds.csv')
    pred=pd.read_parquet(REPORT_DIR/'validation_predictions.parquet')
    rf=pred[pred.model=='random_forest'].copy();prior=pred[pred.model=='corner_prior'][['fight_id','probability_a']].rename(columns={'probability_a':'prior'})
    paired=rf.merge(prior,on='fight_id',validate='one_to_one')
    y=paired.target.to_numpy();p=paired.probability_a.to_numpy();q=paired.prior.to_numpy()
    loss=lambda z: -(y*np.log(z)+(1-y)*np.log(1-z))
    events=pd.DataFrame({'event':paired.event_id,'n':1,'accuracy_gain':(y==(p>=.5)).astype(int)-(y==(q>=.5)).astype(int),'log_loss_gain':loss(q)-loss(p)}).groupby('event').sum().to_numpy()
    draws=events[np.random.default_rng(42).integers(0,len(events),size=(2000,len(events)))].sum(axis=1)
    ci={key:np.quantile(draws[:,i]/draws[:,0],[.025,.975]).tolist() for i,key in [(1,'accuracy_gain'),(2,'log_loss_gain')]}
    buckets=[]
    for model,g in pred.groupby('model'):
        low=g[['a_pre_observed_fights','b_pre_observed_fights']].min(axis=1)
        for label,mask in [('one_or_both_zero',low==0),('both_1_to_2_min',low.between(1,2)),('both_at_least_3',low>=3)]:
            part=g[mask]
            buckets.append(dict(model=model,group=label,n=len(part),accuracy=accuracy_score(part.target,part.probability_a>=.5),log_loss=log_loss(part.target,part.probability_a,labels=[0,1])))
    pd.DataFrame(buckets).to_csv(REPORT_DIR/'experience_audit.csv',index=False)
    corr=data[features].corr()
    redundant=[]
    for i,a in enumerate(features):
        for b in features[i+1:]:
            if abs(corr.loc[a,b])>.98:redundant.append(dict(feature_a=a,feature_b=b,correlation=float(corr.loc[a,b])))
    pd.DataFrame(redundant).to_csv(REPORT_DIR/'feature_redundancy.csv',index=False)
    contexts=[c for c in ['title_bout','scheduled_rounds','overtime_rounds'] if c in data]
    diff=[c for c in features if c.startswith('diff_')]+contexts
    sets={'differences_only':diff,'differences_without_elo':[c for c in diff if c!='diff_pre_elo'],'elo_and_experience':['diff_pre_elo','diff_pre_observed_fights','diff_pre_win_rate','diff_pre_recent3_win_rate','diff_pre_layoff_days']+contexts}
    results=[];frames=[]
    model=build_models()['logistic_regression']
    for name,cols in sets.items():
        for year in range(2019,2025):
            train=data[data.event_date<pd.Timestamp(year,1,1)];test=data[data.event_date.dt.year==year]
            fitted=clone(model).fit(train[cols],train.target);p=fitted.predict_proba(test[cols])[:,1]
            frames.append(pd.DataFrame(dict(experiment=name,fight_id=test.fight_id,event_id=test.event_id,target=test.target,probability=p)))
        print('Completed ablation:',name,flush=True)
    for name,g in pd.concat(frames).groupby('experiment'):
        results.append(dict(experiment=name,n=len(g),features=len(sets[name]),accuracy=accuracy_score(g.target,g.probability>=.5),log_loss=log_loss(g.target,g.probability),roc_auc=roc_auc_score(g.target,g.probability)))
    result=pd.DataFrame(results);result.to_csv(REPORT_DIR/'feature_ablations.csv',index=False)
    audit=dict(paired_rf_vs_prior_ci=ci,redundant_pairs=len(redundant),missing_requested_years=[2010,2011,2012,2013],first_observed_date=str(data.event_date.min()),
               notes=['No event index HTML was supplied, so missing early-year source links cannot be diagnosed from these tables.',
                      'A/B/difference triplets are exactly algebraically redundant; 83 columns do not represent 83 independent signals.',
                      'All ablations reuse development validation years; they are exploratory, not final test evidence.',
                      'No current attributes were added and no 2025+ outcomes were scored.'])
    (REPORT_DIR/'feature_audit.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit,indent=2));print(result.to_string(index=False))

if __name__=='__main__':main()
