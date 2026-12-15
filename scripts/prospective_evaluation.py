"""Lock prediction artifacts, then score verified results without overwriting locks."""
import argparse,hashlib,json,os
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,log_loss,brier_score_loss
from ufc_predictor.config import REPORT_DIR
from ufc_predictor.storage.database import Database


def lock(source):
    manifest=json.loads((source/'manifest.json').read_text())
    if manifest.get('model_name')!='symmetric_age_logistic.joblib':raise ValueError('Only reviewed symmetric candidate can be locked')
    pred=pd.read_csv(source/'card_predictions.csv')
    if pred.provider_event_id.duplicated().any():raise ValueError('Duplicate predictions')
    if pred.order_sensitivity_pp.gt(1e-8).any():raise ValueError('Order invariance violated')
    if (pd.to_datetime(pred.predicted_at,utc=True)>=pd.to_datetime(pred.ufc_event_date,utc=True)).any():raise ValueError('Predictions must precede event-date midnight UTC')
    # Raw file bytes, not reconstructed CSV, determine the immutable ID.
    data=(source/'card_predictions.csv').read_bytes();odds=(source/'bookmaker_comparison.csv').read_bytes()
    digest=hashlib.sha256(data+odds+(source/'manifest.json').read_bytes()).hexdigest()
    target=REPORT_DIR/'prospective'/digest
    if target.exists():
        if (target/'card_predictions.csv').read_bytes()!=data or (target/'bookmaker_comparison.csv').read_bytes()!=odds:raise ValueError('Locked artifact was modified')
        print('Existing lock verified:',digest);return
    target.mkdir(parents=True)
    (target/'card_predictions.csv').write_bytes(data);(target/'bookmaker_comparison.csv').write_bytes(odds)
    (target/'prediction_manifest.json').write_bytes((source/'manifest.json').read_bytes())
    (target/'lock.json').write_text(json.dumps(dict(lock_id=digest,locked_at=datetime.now(timezone.utc).isoformat(),n=len(pred),candidate=manifest['model_name'],model_sha256=manifest['model_sha256'],prediction_time=manifest['predicted_at'],notes=['Probabilities fixed before outcomes; retain all decisive matchups regardless of market disagreement.','Draws, no contests and cancellations recorded separately; never relabeled as losses.','This ledger evaluates probabilities; quoted EV is not verified executable betting ROI.']),indent=2))
    template=pred[['provider_event_id','fighter_home','fighter_away']].copy();template['result']='';template['result_observed_at']='';template['result_source_url']=''
    template.to_csv(target/'results_template.csv',index=False)
    print('Locked predictions:',len(pred),'ID:',digest)


def score(directory,results):
    cfg=json.loads((directory/'lock.json').read_text())
    digest=hashlib.sha256((directory/'card_predictions.csv').read_bytes()+(directory/'bookmaker_comparison.csv').read_bytes()+(directory/'prediction_manifest.json').read_bytes()).hexdigest()
    if digest!=cfg['lock_id']:raise ValueError('Lock content changed')
    r=pd.read_csv(results);required={'provider_event_id','result','result_observed_at','result_source_url'}
    if not required.issubset(r):raise ValueError('Missing result fields')
    if r[list(required)].isna().any().any():raise ValueError('Incomplete results; empty templates cannot be scored')
    if r.provider_event_id.duplicated().any():raise ValueError('Duplicate result IDs')
    if not r.result.isin(['home','away','draw','no_contest','cancelled']).all():raise ValueError('Invalid outcome')
    pred=pd.read_csv(directory/'card_predictions.csv')
    if not set(r.provider_event_id).issubset(set(pred.provider_event_id)):raise ValueError('Unknown result IDs')
    joined=pred.merge(r[list(required)],on='provider_event_id',validate='one_to_one')
    if (pd.to_datetime(joined.result_observed_at,utc=True)<pd.to_datetime(joined.ufc_event_date,utc=True)+pd.Timedelta(days=1)).any():raise ValueError('Use verified post-event results observed after event-date UTC day ends')
    decisive=joined[joined.result.isin(['home','away'])];y=(decisive.result=='home').astype(int);p=decisive.p_home
    summary=dict(lock_id=cfg['lock_id'],scored_at=datetime.now(timezone.utc).isoformat(),locked_fights=len(pred),reported=len(joined),pending=len(pred)-len(joined),nonbinary_or_cancelled=len(joined)-len(decisive),decisive=len(decisive))
    if len(decisive):summary.update(accuracy=accuracy_score(y,p>=.5),log_loss=log_loss(y,p,labels=[0,1]),brier=brier_score_loss(y,p),market_log_loss=log_loss(y,decisive.market_p_home_median,labels=[0,1]))
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    (directory/(stamp+'_score.json')).write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('lock');a.add_argument('snapshot',type=Path)
    a=sub.add_parser('score');a.add_argument('lock_directory',type=Path);a.add_argument('results_csv',type=Path)
    a=p.parse_args()
    if a.action=='lock':lock(a.snapshot)
    else:score(a.lock_directory,a.results_csv)
    # Import only after the immutable files have been successfully written.
    database=Database(os.environ.get('UFC_DATABASE_PATH') or REPORT_DIR/'dashboard.sqlite3')
    print('Database synchronized:',json.dumps(database.import_reports(REPORT_DIR)))

if __name__=='__main__':main()
