import importlib.util
from pathlib import Path
import pandas as pd
import pytest

spec=importlib.util.spec_from_file_location('holdout_eval',Path(__file__).parents[1]/'scripts/evaluate_round_state_holdout.py')
mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

def test_scores_and_ece_are_finite():
    y=[0,1,0,1]; p=[.05,.95,.05,.95]
    s=mod.scores(y,p)
    assert s['n']==4 and s['log_loss']<.6 and s['brier']<.2
    assert mod.ece(y,p)==pytest.approx(.05)

def test_event_cluster_bootstrap_reproducible():
    frame=pd.DataFrame({'event_id':['e1','e1','e2','e3'],'target':[0,1,0,1],
        'probability_calibrated':[.2,.8,.3,.7],'probability_baseline':[.4,.6,.4,.6]})
    a=mod.cluster_bootstrap(frame,reps=50,seed=7)
    b=mod.cluster_bootstrap(frame,reps=50,seed=7)
    assert a==b and a['event_cluster_bootstrap_95ci'][0] <= a['event_cluster_bootstrap_95ci'][1]
