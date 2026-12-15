"""Year-forward log-odds combination; market data provenance remains conditional."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


def logit(p):
    p=np.asarray(p,dtype=float)
    if not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all():raise ValueError('Invalid probabilities')
    p=np.clip(p,1e-6,1-1e-6)
    return np.log(p/(1-p))


class MarketBlend:
    def __init__(self,market_only=False):
        self.market_only=market_only
        self.model=LogisticRegression(C=1,fit_intercept=False,max_iter=2000,random_state=42)

    def design(self,baseline,market):
        return logit(market).reshape(-1,1) if self.market_only else np.column_stack([logit(baseline),logit(market)])

    def fit(self,baseline,market,target):
        x=self.design(baseline,market);y=np.asarray(target)
        if not np.isin(y,[0,1]).all():raise ValueError('Binary outcomes required')
        self.model.fit(np.r_[x,-x],np.r_[y,1-y],sample_weight=np.full(2*len(y),.5))
        return self

    def probability(self,baseline,market):
        return self.model.predict_proba(self.design(baseline,market))[:,1]


def year_forward(data):
    """Earliest year is training-only; every later fold uses strictly earlier years."""
    if data.fight_id.duplicated().any():raise ValueError('Duplicate fights')
    d=data.copy();d['year']=pd.to_datetime(d.event_date).dt.year
    rows=[];folds=[]
    years=sorted(d.year.unique())
    for year in years[1:]:
        train=d[d.year<year];test=d[d.year==year].copy()
        if pd.to_datetime(train.event_date).max()>=pd.to_datetime(test.event_date).min():raise ValueError('Temporal overlap')
        fit=MarketBlend().fit(train.probability,train.market_probability,train.target)
        market_fit=MarketBlend(True).fit(train.probability,train.market_probability,train.target)
        test['baseline']=test.probability;test['market']=test.market_probability
        test['blend']=fit.probability(test.probability,test.market_probability)
        test['calibrated_market']=market_fit.probability(test.probability,test.market_probability)
        rows.append(test)
        folds.append(dict(test_year=int(year),train_n=len(train),test_n=len(test),train_end=str(train.event_date.max()),test_start=str(test.event_date.min()),
            baseline_logit_coefficient=float(fit.model.coef_[0,0]),market_logit_coefficient=float(fit.model.coef_[0,1]),calibrated_market_coefficient=float(market_fit.model.coef_[0,0])))
    return pd.concat(rows,ignore_index=True) if rows else d.iloc[:0],folds
