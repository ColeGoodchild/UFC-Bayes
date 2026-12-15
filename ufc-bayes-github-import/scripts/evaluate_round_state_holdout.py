#!/usr/bin/env python3
"""Evaluate frozen 2025+ round-state holdout predictions, never training on them."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score


def scores(y, p):
    y=np.asarray(y,dtype=int); p=np.clip(np.asarray(p,dtype=float),1e-8,1-1e-8)
    return {'n':int(len(y)), 'log_loss':float(log_loss(y,p,labels=[0,1])),
            'brier':float(brier_score_loss(y,p)), 'accuracy':float(accuracy_score(y,p>=.5)),
            'auc':float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None}


def ece(y,p,bins=10):
    y=np.asarray(y); p=np.asarray(p); total=0.0
    edges=np.linspace(0,1,bins+1)
    for i in range(bins):
        m=(p>=edges[i]) & ((p<edges[i+1]) if i<bins-1 else (p<=edges[i+1]))
        if m.any(): total+=float(m.mean()*abs(p[m].mean()-y[m].mean()))
    return total


def cluster_bootstrap(g, reps=1000, seed=42):
    rng=np.random.default_rng(seed); events=g.event_id.astype(str).to_numpy(); unique=np.unique(events)
    groups={e:np.flatnonzero(events==e) for e in unique}
    y=g.target.to_numpy(int); p=np.clip(g.probability_calibrated.to_numpy(float),1e-8,1-1e-8)
    b=np.clip(g.probability_baseline.to_numpy(float),1e-8,1-1e-8)
    lp=-(y*np.log(p)+(1-y)*np.log1p(-p)); lb=-(y*np.log(b)+(1-y)*np.log1p(-b))
    gains=[]
    for _ in range(reps):
        idx=np.concatenate([groups[e] for e in rng.choice(unique,len(unique),replace=True)])
        gains.append(float(np.mean(lb[idx]-lp[idx])))
    return {'mean_log_loss_gain_vs_baseline':float(np.mean(lb-lp)),
            'event_cluster_bootstrap_95ci':[float(np.quantile(gains,.025)),float(np.quantile(gains,.975))],
            'bootstrap_replicates':reps,'bootstrap_unit':'event'}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',default='reports/bayesian_round_state_validation_holdout_predictions.csv')
    ap.add_argument('--output',default='reports/PHASE10_HOLDOUT_EVALUATION.json')
    ap.add_argument('--bootstrap-reps',type=int,default=1000)
    a=ap.parse_args(); df=pd.read_csv(a.input)
    required={'fight_id','event_id','target','round','probability_calibrated','probability_baseline','model'}
    if not required.issubset(df.columns): raise SystemExit(f'Missing columns: {sorted(required-set(df.columns))}')
    if not df.target.isin([0,1]).all(): raise SystemExit('target must be binary')
    if df.duplicated(['fight_id','round','model']).any(): raise SystemExit('duplicate fight/round/model predictions')
    out={'source':str(a.input),'period':'2025+ untouched historical holdout','timestamp_valid_live_replay':False,
         'interpretation':'Retrospective completed-round predictive validation only; no timestamp-attested odds or event stream.',
         'models':{}}
    for model,g0 in df.groupby('model'):
        model_out={'rounds':{},'pooled_round_rows':None}
        for rnd,g in g0.groupby('round'):
            y=g.target.to_numpy(int); pc=g.probability_calibrated.to_numpy(float); pb=g.probability_baseline.to_numpy(float)
            if not np.isfinite(pc).all() or not np.isfinite(pb).all() or ((pc<0)|(pc>1)).any(): raise SystemExit('invalid probability')
            model_out['rounds'][str(int(rnd))]={'calibrated':scores(y,pc),'survival_conditioned_baseline':scores(y,pb),
                'ece_calibrated_10bin':ece(y,pc),'ece_baseline_10bin':ece(y,pb),**cluster_bootstrap(g,a.bootstrap_reps,42+int(rnd))}
        model_out['pooled_round_rows']={'n':int(len(g0)),'warning':'Repeated fights across rounds are dependent; do not interpret pooled rows as independent bouts.'}
        out['models'][str(model)]=model_out
    Path(a.output).parent.mkdir(parents=True,exist_ok=True); Path(a.output).write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__': main()
