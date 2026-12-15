"""One-shot current MMA odds collection. Reads the key only from environment."""
import argparse,json,os,sys,time
from email.utils import parsedate_to_datetime
from datetime import datetime,timezone
from pathlib import Path
import requests

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ufc_predictor.operations.collection import CollectionLedger, CollectionBlocked

ENDPOINT='https://api.the-odds-api.com/v4/sports/mma_mixed_martial_arts/odds'


class CollectionError(ValueError):
    pass


def retry_delay(value):
    if value is None:return 2.0
    try:seconds=float(value)
    except (TypeError,ValueError):
        try:seconds=(parsedate_to_datetime(value)-datetime.now(timezone.utc)).total_seconds()
        except (TypeError,ValueError):return None
    return max(0,seconds) if seconds<=15 else None


def fetch(key,region,ledger,run_id,max_attempts=1,get=requests.get,sleep=time.sleep):
    if max_attempts not in (1,2,3):raise CollectionError('Use between one and three attempts')
    for number in range(max_attempts):
        attempt=ledger.reserve_attempt(run_id)
        try:
            response=get(ENDPOINT,params=dict(apiKey=key,regions=region,markets='h2h',oddsFormat='decimal'),timeout=(10,30),allow_redirects=False)
        except requests.RequestException:
            ledger.response(attempt,'network_uncertain')
            raise CollectionError('Network request failed; its credit reservation is retained. No automatic retry.') from None
        ledger.response(attempt,'received',response.headers,response.status_code)
        if response.status_code==200:
            try:data=response.json()
            except ValueError:raise CollectionError('Odds API returned invalid JSON; no retry.') from None
            if not isinstance(data,list) or not all(isinstance(event,dict) for event in data):
                raise CollectionError('Unexpected Odds API response schema; no retry.')
            return response,data
        retryable=response.status_code in (429,502,503,504)
        delay=retry_delay(response.headers.get('Retry-After'))
        if retryable and number+1<max_attempts and delay is not None:
            ledger.response(attempt,'retryable_http',response.headers,response.status_code)
            sleep(delay)
            continue
        raise CollectionError(f'Odds API returned HTTP {response.status_code}; collection stopped.')


def collect(key,region,output,ledger=None,max_attempts=1):
    if not key:raise CollectionError('ODDS_API_KEY is not set in this terminal.')
    output=Path(output)
    ledger=ledger or CollectionLedger(output/'collection.sqlite3')
    ledger.seed_snapshot(output)
    run_id=ledger.begin(region)
    target=None
    try:
        response,data=fetch(key,region,ledger,run_id,max_attempts)
        target,summary=save_snapshot(response,data,region,output)
        ledger.finish(run_id,'succeeded',snapshot=target)
        print(json.dumps(summary,indent=2))
        return target
    except (CollectionError,CollectionBlocked) as error:
        ledger.finish(run_id,'failed',reason=str(error),snapshot=target)
        raise
    except BaseException:
        # Do not log arbitrary exceptions: network errors can carry a secret URL.
        ledger.finish(run_id,'interrupted',reason='Interrupted or local snapshot write failed',snapshot=target)
        raise CollectionError('Collection interrupted or snapshot write failed. Inspect saved files and run status before retrying.') from None


def save_snapshot(response,data,region,output):
    now=datetime.now(timezone.utc)
    quota={k:response.headers.get(k) for k in ('x-requests-remaining','x-requests-used','x-requests-last')}
    output.mkdir(parents=True,exist_ok=True)
    name=now.strftime('%Y%m%dT%H%M%S%fZ')
    payload=dict(collected_at=now.isoformat(),region=region,market='h2h',sport='mma_mixed_martial_arts',quota=quota,events=data)
    target=output/(name+'.json')
    temporary=output/(name+'.json.tmp')
    temporary.write_text(json.dumps(payload,indent=2),encoding='utf-8');temporary.replace(target)
    rows=[]
    for event in data:
        for book in event.get('bookmakers',[]):
            for market in book.get('markets',[]):
                if market.get('key')!='h2h':continue
                outcomes=market.get('outcomes',[])
                by_name={o.get('name'):o.get('price') for o in outcomes}
                home,away=event.get('home_team'),event.get('away_team')
                # Retain only verified paired two-way markets. Preserve other responses in raw JSON.
                if len(outcomes)!=2 or home not in by_name or away not in by_name:continue
                prices=[by_name[home],by_name[away]]
                if not all(isinstance(v,(int,float)) and v>1 for v in prices):continue
                rows.append(dict(provider_event_id=event.get('id'),commence_time=event.get('commence_time'),fighter_home=home,fighter_away=away,bookmaker=book.get('key'),market_updated_at=market.get('last_update') or book.get('last_update'),collected_at=now.isoformat(),decimal_odds_home=prices[0],decimal_odds_away=prices[1]))
    import pandas as pd
    columns=['provider_event_id','commence_time','fighter_home','fighter_away','bookmaker','market_updated_at','collected_at','decimal_odds_home','decimal_odds_away']
    pd.DataFrame(rows,columns=columns).to_csv(output/(name+'.csv'),index=False)
    return target,dict(events=len(data),paired_bookmaker_quotes=len(rows),quota=quota,saved_snapshot=str(target))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--region',choices=['us','us2','uk','eu','au'],default='us')
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'data'/'odds_api')
    parser.add_argument('--max-attempts',type=int,choices=[1,2,3],default=1)
    parser.add_argument('--status',action='store_true',help='Show local logs/quota without making a network request')
    args=parser.parse_args()
    ledger=CollectionLedger(args.output/'collection.sqlite3')
    ledger.seed_snapshot(args.output)
    if args.status:
        print(json.dumps(ledger.status(),indent=2));return
    try:collect(os.environ.get('ODDS_API_KEY'),args.region,args.output,ledger,args.max_attempts)
    except (CollectionError,CollectionBlocked) as error:raise SystemExit(str(error)) from None

if __name__=='__main__':main()
