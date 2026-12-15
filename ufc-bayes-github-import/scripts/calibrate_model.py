"""Expanding chronological calibration of out-of-sample development predictions."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss,brier_score_loss,accuracy_score
from ufc_predictor.config import REPORT_DIR


def logit(p):
    p=np.clip(np.asarray(p),1e-6,1-1e-6)
    return np.log(p/(1-p)).reshape(-1,1)


def main():
    d=pd.read_parquet(REPORT_DIR/'rolling_validation_predictions.parquet')
    d=d[d.experiment=='baseline_plus_age'].copy()
    assert d.year.max()<2025
    frames=[];folds=[]
    # 2019 provides initial out-of-sample calibration history.
    for year in range(2020,2025):
        past=d[d.year<year];test=d[d.year==year]
        assert past.year.max()<test.year.min()
        assert set(past.event_id).isdisjoint(test.event_id)
        platt=LogisticRegression(C=1e6,max_iter=2000).fit(logit(past.probability),past.target)
        iso=IsotonicRegression(out_of_bounds='clip').fit(past.probability,past.target)
        probs={'raw':test.probability.to_numpy(),'platt':platt.predict_proba(logit(test.probability))[:,1],'isotonic':iso.predict(test.probability)}
        for name,p in probs.items():
            # Tiny clip avoids infinite log loss for isotonic endpoints.
            p=np.clip(p,1e-6,1-1e-6)
            frame=test[['fight_id','event_id','year','target']].copy();frame['method']=name;frame['p']=p;frames.append(frame)
            folds.append(dict(year=year,method=name,n=len(test),calibration_n=len(past),log_loss=log_loss(test.target,p),brier=brier_score_loss(test.target,p),accuracy=accuracy_score(test.target,p>=.5)))
    out=pd.concat(frames,ignore_index=True);rows=[];bins=[]
    ref=out[out.method=='raw'][['fight_id','p']].rename(columns={'p':'raw_p'})
    for method,g in out.groupby('method'):
        g=g.merge(ref,on='fight_id',validate='one_to_one');y=g.target.to_numpy();p=g.p.to_numpy();q=g.raw_p.to_numpy()
        loss=lambda z:-(y*np.log(z)+(1-y)*np.log(1-z))
        ev=pd.DataFrame({'event':g.event_id,'n':1,'gain':loss(q)-loss(p)}).groupby('event').sum().to_numpy()
        draws=ev[np.random.default_rng(42).integers(0,len(ev),size=(2000,len(ev)))].sum(axis=1)
        ci=np.quantile(draws[:,1]/draws[:,0],[.025,.975])
        fit=LogisticRegression(C=1e6,max_iter=2000).fit(logit(p),y)
        ece=0
        for i in range(10):
            mask=(p>=i/10)&(p<(i+1)/10 if i<9 else p<=1)
            if mask.any():
                mean=float(p[mask].mean());actual=float(y[mask].mean());n=int(mask.sum());ece+=n/len(g)*abs(mean-actual)
                bins.append(dict(method=method,bin_low=i/10,bin_high=(i+1)/10,n=n,mean_probability=mean,actual_a_win_rate=actual))
        rows.append(dict(method=method,n=len(g),log_loss=log_loss(y,p),brier=brier_score_loss(y,p),accuracy=accuracy_score(y,p>=.5),ece10=ece,calibration_intercept=float(fit.intercept_[0]),calibration_slope=float(fit.coef_[0,0]),logloss_gain_ci_low=ci[0],logloss_gain_ci_high=ci[1]))
    result=pd.DataFrame(rows).sort_values('log_loss')
    result.to_csv(REPORT_DIR/'calibration_summary.csv',index=False)
    pd.DataFrame(folds).to_csv(REPORT_DIR/'calibration_folds.csv',index=False)
    pd.DataFrame(bins).to_csv(REPORT_DIR/'calibration_bins.csv',index=False)
    out.to_parquet(REPORT_DIR/'calibration_predictions.parquet',index=False)
    (REPORT_DIR/'calibration_config.json').write_text(json.dumps(dict(initial_calibration_year=2019,evaluation_years=list(range(2020,2025)),holdout_scored=False,platt='logistic regression on raw probability logits; C=1e6',probability_clip=1e-6,notes=['Calibrators fit only earlier out-of-sample years; base model is retrained annually.','Pooled slope/intercept are descriptive diagnostics, not fitted production calibrators.','ECE depends on sample and binning; select using log loss and Brier with uncertainty.','2019 is excluded from comparative metrics for every method.','Validation years have informed feature selection; evidence remains exploratory.']),indent=2))
    print(result.to_string(index=False))

if __name__=='__main__': main()
