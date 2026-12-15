"""Development-only age and rolling-history ablations."""
import json
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score,log_loss,brier_score_loss,roc_auc_score
from ufc_predictor.config import PROCESSED_DIR,REPORT_DIR
from ufc_predictor.features.asof import build_snapshots,build_matchups
from ufc_predictor.models.baselines import build_models


def main():
    fights=pd.read_parquet(PROCESSED_DIR/'fights.parquet')
    fights=fights[pd.to_datetime(fights.event_date)<'2025-01-01'].copy()
    stats=pd.read_parquet(PROCESSED_DIR/'fight_stats.parquet')
    stats=stats[stats.fight_id.isin(fights.fight_id)]
    snapshots=build_snapshots(fights,stats)
    data=build_matchups(fights,snapshots);data.event_date=pd.to_datetime(data.event_date)
    attrs=pd.read_parquet(PROCESSED_DIR/'fighter_attributes.parquet')
    if attrs.fighter_id.duplicated().any():raise ValueError('Duplicate DOB snapshot')
    dob=pd.to_datetime(attrs.set_index('fighter_id').dob,errors='coerce')
    for side in ('a','b'):
        birthday=data[f'fighter_{side}_id'].map(dob)
        age=(data.event_date-birthday).dt.days/365.2425
        if ((age<16)|(age>65)).any():raise ValueError('Implausible age requires source review')
        data[f'{side}_age']=age
    data['diff_age']=data.a_age-data.b_age
    # Original baseline explicitly excludes the new rolling columns.
    base=json.loads((REPORT_DIR/'feature_quality.json').read_text())['feature_columns']
    base=[c for c in base if c.startswith('diff_') and 'last3_' not in c and 'last5_' not in c]+['title_bout','scheduled_rounds','overtime_rounds']
    rolling=[c for c in data if c.startswith('diff_pre_last')]
    age=['a_age','b_age','diff_age']
    sets={'baseline29':base,'baseline_plus_age':base+age,'baseline_plus_last3':base+[c for c in rolling if 'last3_' in c],'baseline_plus_last5':base+[c for c in rolling if 'last5_' in c],'baseline_plus_age_and_rolling':base+age+rolling}
    predictions=[];folds=[]
    for name,cols in sets.items():
        for year in range(2019,2025):
            train=data[data.event_date<pd.Timestamp(year,1,1)];test=data[data.event_date.dt.year==year]
            model=clone(build_models()['logistic_regression']).fit(train[cols],train.target)
            p=model.predict_proba(test[cols])[:,1]
            frame=test[['fight_id','event_id','target']].copy();frame['experiment']=name;frame['probability']=p;frame['year']=year;predictions.append(frame)
            folds.append(dict(experiment=name,year=year,n=len(test),accuracy=accuracy_score(test.target,p>=.5),log_loss=log_loss(test.target,p)))
        print('Completed',name,flush=True)
    pred=pd.concat(predictions);summary=[]
    ref=pred[pred.experiment=='baseline29'][['fight_id','probability']].rename(columns={'probability':'baseline_p'})
    for name,g in pred.groupby('experiment'):
        g=g.merge(ref,on='fight_id',validate='one_to_one');y=g.target.to_numpy();p=g.probability.to_numpy();q=g.baseline_p.to_numpy()
        loss=lambda z:-(y*np.log(np.clip(z,1e-15,1-1e-15))+(1-y)*np.log(np.clip(1-z,1e-15,1-1e-15)))
        ev=pd.DataFrame({'event':g.event_id,'n':1,'gain':loss(q)-loss(p)}).groupby('event').sum().to_numpy()
        draws=ev[np.random.default_rng(42).integers(0,len(ev),size=(2000,len(ev)))].sum(axis=1);ci=np.quantile(draws[:,1]/draws[:,0],[.025,.975])
        summary.append(dict(experiment=name,features=len(sets[name]),n=len(g),accuracy=accuracy_score(y,p>=.5),log_loss=log_loss(y,p),brier=brier_score_loss(y,p),auc=roc_auc_score(y,p),logloss_gain_ci_low=ci[0],logloss_gain_ci_high=ci[1]))
    result=pd.DataFrame(summary).sort_values('log_loss');result.to_csv(REPORT_DIR/'rolling_summary.csv',index=False)
    pd.DataFrame(folds).to_csv(REPORT_DIR/'rolling_folds.csv',index=False)
    pred.to_parquet(REPORT_DIR/'rolling_validation_predictions.parquet',index=False)
    data.to_parquet(PROCESSED_DIR/'development_rolling_dataset.parquet',index=False)
    (REPORT_DIR/'rolling_config.json').write_text(json.dumps(dict(feature_sets=sets,validation_years=list(range(2019,2025)),holdout_scored=False,missing_age_rows=int(data.diff_age.isna().sum()),notes=['Age calculated from current DOB snapshot; assumes recorded DOB is accurate and unchanged.','Rolling windows select last N observed fights, retaining draw/NC bouts; win rate counts decisive bouts only.','Rates use complete statistics and actual minutes; all-zero denominators remain missing.','All additions are exploratory validation experiments; no hyperparameter tuning.']),indent=2))
    print(result.to_string(index=False))

if __name__=='__main__':main()
