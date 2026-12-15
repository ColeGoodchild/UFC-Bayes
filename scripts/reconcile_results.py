"""Reconcile completed normalized fights to locked provider IDs; no guessed outcomes."""
import argparse,json,subprocess,sys
from pathlib import Path
from datetime import datetime,timezone
import pandas as pd
from ufc_predictor.config import PROCESSED_DIR


def reconcile(predictions,fights,observed_at,source_index):
    rows=[];pending=[]
    for p in predictions.to_dict('records'):
        day=str(p['ufc_event_date'])[:10]
        eligible=fights[fights.event_date.astype(str).str[:10].eq(day)]
        eligible=eligible[((eligible.fighter_a_id==p['fighter_home_id'])&(eligible.fighter_b_id==p['fighter_away_id']))|((eligible.fighter_a_id==p['fighter_away_id'])&(eligible.fighter_b_id==p['fighter_home_id']))]
        if len(eligible)!=1:
            pending.append(dict(provider_event_id=p['provider_event_id'],reason='not present in completed source; cancellation is not inferred' if eligible.empty else 'ambiguous completed pair'))
            continue
        f=eligible.iloc[0]
        if f.winner in ('draw','no_contest'):outcome=f.winner
        elif f.winner in ('A','B'):
            winner_id=f.fighter_a_id if f.winner=='A' else f.fighter_b_id
            outcome='home' if winner_id==p['fighter_home_id'] else 'away'
        else:
            pending.append(dict(provider_event_id=p['provider_event_id'],reason='unrecognized source outcome'));continue
        if not isinstance(f.fight_url,str) or not f.fight_url.startswith(('http://ufcstats.com/fight-details/','https://ufcstats.com/fight-details/')):
            raise ValueError('Missing authoritative source URL')
        rows.append(dict(provider_event_id=p['provider_event_id'],fighter_home_id=p['fighter_home_id'],fighter_away_id=p['fighter_away_id'],result=outcome,result_observed_at=observed_at,result_source_url=f.fight_url,ufcstats_fight_id=f.fight_id))
    return pd.DataFrame(rows,columns=['provider_event_id','fighter_home_id','fighter_away_id','result','result_observed_at','result_source_url','ufcstats_fight_id']),pending


def main():
    parser=argparse.ArgumentParser();parser.add_argument('lock_directory',type=Path);parser.add_argument('--fights',type=Path,default=PROCESSED_DIR/'fights.parquet');parser.add_argument('--score',action='store_true');args=parser.parse_args()
    pred=pd.read_csv(args.lock_directory/'card_predictions.csv');now=datetime.now(timezone.utc)
    if pd.to_datetime(pred.ufc_event_date,utc=True).max()+pd.Timedelta(days=1)>pd.Timestamp(now):
        raise SystemExit('Event is not finished under the conservative date cutoff. No results written.')
    fights=pd.read_parquet(args.fights)
    result,pending=reconcile(pred,fights,now.isoformat(),None)
    folder=args.lock_directory/'reconciliations'/now.strftime('%Y%m%dT%H%M%S%fZ');folder.mkdir(parents=True)
    path=folder/'verified_results.csv';result.to_csv(path,index=False)
    report=dict(locked=len(pred),matched=len(result),pending=pending,observed_at=now.isoformat(),source_dataset=str(args.fights),source_latest_date=str(fights.event_date.max()))
    (folder/'reconciliation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    if args.score and len(result):subprocess.run([sys.executable,str(Path(__file__).with_name('prospective_evaluation.py')),'score',str(args.lock_directory),str(path)],check=True)
    elif args.score:print('No verified outcomes available; no score created.')

if __name__=='__main__':main()
