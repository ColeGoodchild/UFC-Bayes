import argparse,json,re,unicodedata
from collections import defaultdict
from pathlib import Path
import pandas as pd
from ufc_predictor.config import PROCESSED_DIR,REPORT_DIR


def normalize(x):return re.sub('[^a-z0-9]','',unicodedata.normalize('NFKD',str(x)).encode('ascii','ignore').decode().lower())


def main():
    parser=argparse.ArgumentParser();parser.add_argument('snapshot',type=Path);args=parser.parse_args()
    snapshot=json.loads(args.snapshot.read_text())
    fighters=pd.read_parquet(PROCESSED_DIR/'fighters.parquet');index=defaultdict(list)
    for r in fighters.to_dict('records'):index[normalize(r['fighter_name'])].append(r)
    events=[];unresolved=set()
    collected=pd.Timestamp(snapshot['collected_at'])
    for event in snapshot['events']:
        row=dict(provider_event_id=event['id'],commence_time=event['commence_time'],bookmakers=len(event['bookmakers']),confirmed_ufc_card=False)
        for side in ['home','away']:
            name=event[side+'_team'];matches=index[normalize(name)];row['fighter_'+side]=name
            row['fighter_'+side+'_id']=matches[0]['fighter_id'] if len(matches)==1 else None
            row['match_'+side]='exact_normalized' if len(matches)==1 else 'ambiguous' if matches else 'unresolved'
            if len(matches)!=1:unresolved.add(name)
        row['both_ids_matched']=bool(row['fighter_home_id'] and row['fighter_away_id'])
        row['days_ahead']=(pd.Timestamp(event['commence_time'])-collected).total_seconds()/86400
        row['review_reason']='Upcoming UFC card verification required; distant dates may be speculative'
        events.append(row)
    out=pd.DataFrame(events);out.to_csv(REPORT_DIR/'odds_identity_audit.csv',index=False)
    report=dict(listed_matchups=len(events),both_ids_exactly_matched=int(out.both_ids_matched.sum()),unresolved_names=sorted(unresolved),markets_over_90_days_ahead=int((out.days_ahead>90).sum()),without_bookmakers=int(out.bookmakers.eq(0).sum()),confirmed_cards=0,predictions_generated=0,notes=['Matched fighter identity does not establish UFC membership or a confirmed booking.','Provider home/away is not UFCStats A/B ordering.','Name aliases require reviewed mappings; unresolved matches are not guessed.'])
    (REPORT_DIR/'odds_identity_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
