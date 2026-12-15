"""Symmetric development comparisons; no deployment or wager execution."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,log_loss,brier_score_loss,roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CANDIDATES=('symmetric_baseline','symmetric_regularized','symmetric_rolling','symmetric_boosted')


def design(data,base_features,name):
    columns=list(base_features)
    if name in ('symmetric_rolling','symmetric_boosted'):
        columns+=sorted(c for c in data if c.startswith('diff_pre_last') and c not in columns)
    x=data[columns].copy()
    if name in ('symmetric_rolling','symmetric_boosted'):
        # Same-for-both context times an odd difference remains odd under swapping.
        if 'scheduled_rounds' in data:
            for col in ['diff_age','diff_pre_layoff_days','diff_pre_sig_str_per_min','diff_pre_td_per15']:
                if col in x:x[col+'_rounds_interaction']=x[col]*(data.scheduled_rounds-3)
    return x


class SymmetricCandidate:
    def __init__(self,name):
        if name not in CANDIDATES:raise ValueError('Unknown candidate')
        self.name=name
        classifier=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=7,min_samples_leaf=40,learning_rate=.08,l2_regularization=10,early_stopping=False,random_state=42) if name=='symmetric_boosted' else LogisticRegression(C=.1 if name=='symmetric_regularized' else 1,fit_intercept=False,max_iter=2000)
        self.model=Pipeline([('imputer',SimpleImputer(strategy='constant',fill_value=0,keep_empty_features=True)),('scaler',StandardScaler(with_mean=False)),('classifier',classifier)])

    def fit(self,x,y):
        x=x.astype(float)
        augmented=pd.concat([x,-x],ignore_index=True)
        self.model.fit(augmented,np.r_[np.asarray(y),1-np.asarray(y)],classifier__sample_weight=np.full(2*len(y),.5))
        return self

    def probability(self,x):
        x=x.astype(float)
        # Projection also enforces complementarity for nonlinear estimators.
        return .5*(self.model.predict_proba(x)[:,1]+1-self.model.predict_proba(-x)[:,1])


def metrics(y,p):
    y=np.asarray(y);p=np.clip(np.asarray(p),1e-15,1-1e-15)
    return dict(n=len(y),accuracy=float(accuracy_score(y,p>=.5)),log_loss=float(log_loss(y,p,labels=[0,1])),brier=float(brier_score_loss(y,p)),auc=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None)


def calibration_table(pred,bins=10):
    pred=pred.copy();pred['bin']=pd.cut(pred.probability,np.linspace(0,1,bins+1),include_lowest=True)
    return pred.groupby('bin',observed=False).agg(n=('target','size'),mean_probability=('probability','mean'),observed_win_rate=('target','mean')).reset_index().assign(bin=lambda d:d.bin.astype(str))


def event_bootstrap(pred,reference=None,draws=2000,alpha=.05):
    if not 0<alpha<1:raise ValueError("Bootstrap alpha must be between zero and one")
    p=np.clip(pred.probability.to_numpy(),1e-15,1-1e-15);y=pred.target.to_numpy()
    loss=-(y*np.log(p)+(1-y)*np.log(1-p))
    values=pd.DataFrame(dict(event_id=pred.event_id,n=1,loss=loss))
    if reference is not None:
        q=np.clip(reference,1e-15,1-1e-15)
        values['gain']=-(y*np.log(q)+(1-y)*np.log(1-q))-loss
    totals=values.groupby('event_id').sum().to_numpy()
    samples=totals[np.random.default_rng(42).integers(0,len(totals),size=(draws,len(totals)))].sum(axis=1)
    result={'log_loss_95ci':np.quantile(samples[:,1]/samples[:,0],[alpha/2,1-alpha/2]).tolist()}
    if reference is not None:result['log_loss_gain_vs_baseline_95ci']=np.quantile(samples[:,2]/samples[:,0],[alpha/2,1-alpha/2]).tolist()
    return result
