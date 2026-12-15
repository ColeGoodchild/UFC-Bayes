"""Pre-event eligibility and descriptive confidence/coverage diagnostics."""
import numpy as np
import pandas as pd
from ufc_predictor.evaluation.research import metrics


def eligible_history(data, minimum=2, home='a_pre_observed_fights', away='b_pre_observed_fights'):
    if minimum < 0:raise ValueError('Minimum history must be nonnegative')
    return (data[home].ge(minimum) & data[away].ge(minimum)).fillna(False)


def selection_summary(predictions, thresholds=(.5,.6,.65,.7,.75,.8)):
    rows=[]
    for (candidate,training),g in predictions.groupby(['candidate','training']):
        eligible=eligible_history(g)
        confidence=np.maximum(g.probability,1-g.probability)
        correct=(g.probability>=.5).eq(g.target)
        for threshold in thresholds:
            selected=eligible & confidence.ge(threshold)
            n=int(selected.sum())
            rows.append(dict(candidate=candidate,training=training,minimum_prior_bouts=2,threshold=threshold,
                total_fights=len(g),history_eligible=int(eligible.sum()),selected=n,
                coverage_all=n/len(g),coverage_eligible=n/int(eligible.sum()) if eligible.any() else None,
                favorite_accuracy=float(correct[selected].mean()) if n else None,
                mean_favorite_probability=float(confidence[selected].mean()) if n else None,
                **({k:v for k,v in metrics(g.loc[selected,'target'],g.loc[selected,'probability']).items() if k!='accuracy'} if n else dict(log_loss=None,brier=None,auc=None))))
    return pd.DataFrame(rows)
