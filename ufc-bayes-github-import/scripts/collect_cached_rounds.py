"""Recover official rounds from local HTML cache, optionally fetch missing pages."""
import argparse,hashlib,json,time
from datetime import datetime,timezone
import pandas as pd
import requests
from ufc_predictor.config import RAW_DIR,PROCESSED_DIR,REPORT_DIR
from ufc_predictor.data.normalized import validate_page
from ufc_predictor.data.rounds import parse_rounds
from ufc_predictor.features.asof import STAT_KEYS

def main():
    p=argparse.ArgumentParser();p.add_argument('--fetch',action='store_true');p.add_argument('--limit',type=int,default=0);args=p.parse_args()
    if args.limit<0:p.error('limit must be nonnegative')
    fights=pd.read_parquet(PROCESSED_DIR/'fights.parquet');cache=RAW_DIR/'html';cache.mkdir(parents=True,exist_ok=True)
    rows=[];missing=[];failures=[]
    for f in fights.to_dict('records')[:args.limit or None]:
        url=f['fight_url'];path=cache/(hashlib.sha256(url.encode()).hexdigest()+'.html')
        try:
            if not path.exists():
                if not args.fetch:missing.append(f['fight_id']);continue
                time.sleep(1.5);r=requests.get(url,timeout=20);r.raise_for_status();validate_page(r.text,url);path.write_text(r.text,encoding='utf-8')
            html=path.read_text(encoding='utf-8');validate_page(html,url);parsed=parse_rounds(html,f)
            if len(parsed)!=2*f['finish_round']:raise ValueError('Complete explicit round table not found')
            if any(any(x[k] is None for k in STAT_KEYS) for x in parsed):raise ValueError('Missing round statistics')
            rows.extend(parsed)
        except (ValueError,requests.RequestException) as e:failures.append(dict(fight_id=f['fight_id'],reason=str(e)))
    report=dict(created_at=datetime.now(timezone.utc).isoformat(),round_rows=len(rows),missing_cache=len(missing),failures=failures)
    (REPORT_DIR/'cached_round_collection.json').write_text(json.dumps(report,indent=2))
    if rows:
        new=pd.DataFrame(rows);path=PROCESSED_DIR/'fight_rounds.parquet'
        old=pd.read_parquet(path) if path.exists() else new.iloc[:0]
        combined=pd.concat([old[~old.fight_id.isin(new.fight_id)],new],ignore_index=True)
        combined.to_parquet(path,index=False)
        combined.groupby(['fight_id','fighter_id'])[STAT_KEYS].sum().reset_index().to_parquet(PROCESSED_DIR/'round_reconstructed_totals.parquet',index=False)
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
