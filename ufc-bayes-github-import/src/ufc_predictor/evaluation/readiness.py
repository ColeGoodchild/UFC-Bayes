"""Descriptive prospective diagnostics, never automatic strategy promotion."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .paper import verify_paper_lock,load_score,cohort_report


def probability_metrics(probabilities,targets):
    p=np.asarray(probabilities,dtype=float);y=np.asarray(targets,dtype=float)
    if len(p)!=len(y) or not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all() or not np.isin(y,[0,1]).all():raise ValueError('Invalid probability observations')
    if not len(p):return {'n':0,'brier':None,'log_loss':None,'accuracy':None,'calibration':[]}
    clipped=np.clip(p,1e-15,1-1e-15);bins=[]
    bucket=np.minimum((p*10).astype(int),9)
    for index in range(10):
        lower=index/10
        mask=bucket==index
        if mask.any():bins.append(dict(lower=float(lower),upper=float(lower+.1),n=int(mask.sum()),mean_probability=float(p[mask].mean()),observed_frequency=float(y[mask].mean())))
    return dict(n=len(p),brier=float(np.mean((p-y)**2)),log_loss=float(np.mean(-y*np.log(clipped)-(1-y)*np.log(1-clipped))),accuracy=float(np.mean((p>=.5)==y)),calibration=bins)


def audit(reports):
    reports=Path(reports);cohort=cohort_report(reports/'paper_evaluation')
    coverage=[];predictions=[];returns=[];template=[];void=0
    for marker in sorted((reports/'paper_evaluation').glob('*/paper_lock.json')):
        folder=marker.parent;bets,policy,pred=verify_paper_lock(folder)
        c=pd.read_csv(folder/'coverage.csv');coverage.extend(c.to_dict('records'))
        for b in bets.to_dict('records'):
            template.append(dict(paper_lock_id=folder.name,provider_event_id=b['provider_event_id'],bookmaker=b['bookmaker'],side=b['side'],quoted_decimal_odds=b['decimal_odds'],decision_at=b['predicted_at'],availability_checked_at='',available_decimal_odds='',available_stake_limit='',fees_dollars='',evidence_reference='',execution_status='unverified',accepted_at='',accepted_stake_dollars='',accepted_decimal_odds='',receipt_reference=''))
        scores=sorted((folder/'scores').glob('*/summary.json'))
        if not scores:continue
        latest=scores[-1].parent
        if not (latest/'outcomes.csv').exists():continue  # Legacy scores lack complete card outcome evidence.
        rows,summary=load_score(folder,latest);void+=summary['void']
        returns.append(dict(event_date=str(pred.ufc_event_date.iloc[0]),profit=summary['net_units'],pending=summary['pending']))
        outcomes=pd.read_csv(latest/'outcomes.csv');joined=pred.merge(outcomes,on='provider_event_id',suffixes=('','_result'),validate='one_to_one')
        predictions.extend(joined[joined.result.isin(['home','away'])].to_dict('records'))
    curve=[0.];pending_before=False;excluded_later=0
    for r in sorted(returns,key=lambda r:r['event_date']):
        pending_before |= r['pending']>0
        if pending_before:excluded_later+=1;continue
        curve.append(curve[-1]+r['profit'])
    # If any earlier card has never been scored, avoid claiming a continuous equity curve.
    all_cards=len(list((reports/'paper_evaluation').glob('*/paper_lock.json')))
    complete_equity=len(returns)==all_cards and not any(r['pending'] for r in returns)
    drawdown=float(np.max(np.maximum.accumulate(curve)-np.asarray(curve))) if complete_equity and len(curve)>1 else None
    metrics=probability_metrics([p['p_home'] for p in predictions],[p['result']=='home' for p in predictions])
    market=probability_metrics([p['market_p_home_median'] for p in predictions],[p['result']=='home' for p in predictions])
    report=dict(cohort=cohort,coverage_status_counts=pd.Series([c['status'] for c in coverage],dtype=str).value_counts().to_dict(),void_selections=void,
        all_reported_decisive_model_metrics=metrics,matched_market_metrics=market,max_drawdown_units_complete_cohort=drawdown,
        calibration_scope='All reported decisive fights from identity-checked outcome snapshots; pending coverage must accompany metrics.',
        missing_requirements=['Verified sportsbook availability/limits at decision time','Independent timestamp/source attestation','Untouched settled future outcomes'],
        execution_evidence_status='unverified; blank checklist fields must not be treated as zero costs or accepted bets',
        deployment_authorized=False)
    return report,pd.DataFrame(template)
