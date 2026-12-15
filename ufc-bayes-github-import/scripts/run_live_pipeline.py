"""Reusable verified card + snapshot -> identity gate -> predictions -> lock."""
import argparse,json,re,unicodedata,subprocess,sys
from pathlib import Path
from datetime import datetime,timezone
import pandas as pd
from bs4 import BeautifulSoup
from ufc_predictor.config import PROCESSED_DIR,REPORT_DIR,DATA_DIR
from ufc_predictor.data.normalized import parse_event,identifier


def norm(x):return re.sub('[^a-z0-9]','',unicodedata.normalize('NFKD',str(x)).encode('ascii','ignore').decode().lower())


def parse_upcoming(html,url):
    event,_=parse_event(html,url);soup=BeautifulSoup(html,'lxml');rows=[]
    for row in soup.select('tr'):
        links={identifier(a['href']):a.get_text(' ',strip=True) for a in row.select('a[href]') if '/fighter-details/' in a['href']}
        if len(links)==2:
            ids=list(links);rows.append(dict(event_name=event['event_name'],ufc_event_date=event['event_date'],fighter_home_id=ids[0],fighter_away_id=ids[1],fighter_home=links[ids[0]],fighter_away=links[ids[1]],verification_source=url))
    if not rows:raise ValueError('No paired fighter IDs found on upcoming card')
    return pd.DataFrame(rows).drop_duplicates(['fighter_home_id','fighter_away_id'])


def match_quotes(card,snapshot,fighters,aliases):
    index={}
    for r in fighters.to_dict('records'):index.setdefault(norm(r['fighter_name']),[]).append(r['fighter_id'])
    def resolve(name):
        ids=index.get(norm(aliases.get(name,name)),[])
        return ids[0] if len(ids)==1 else None
    pairs={frozenset([r.fighter_home_id,r.fighter_away_id]):r._asdict() for r in card.itertuples(index=False)}
    rows=[];quotes=[];excluded=[]
    for e in snapshot['events']:
        h,a=resolve(e['home_team']),resolve(e['away_team'])
        source=pairs.get(frozenset([h,a])) if h and a else None
        if source is None:excluded.append(dict(provider_event_id=e['id'],reason='Not matched to verified card'));continue
        # Provider timestamp may represent card start; tolerate timezone date boundary only.
        if abs((pd.Timestamp(e['commence_time']).date()-pd.Timestamp(source['ufc_event_date']).date()).days)>1:
            excluded.append(dict(provider_event_id=e['id'],reason='Provider/card date mismatch'));continue
        row=dict(source,provider_event_id=e['id'],fighter_home_id=h,fighter_away_id=a,fighter_home=fighters.set_index('fighter_id').loc[h,'fighter_name'],fighter_away=fighters.set_index('fighter_id').loc[a,'fighter_name'],provider_home_name=e['home_team'],provider_away_name=e['away_team'],provider_commence_time=e['commence_time'],odds_collected_at=snapshot['collected_at'])
        valid=[]
        for b in e['bookmakers']:
            for m in b['markets']:
                outcomes={x['name']:x['price'] for x in m['outcomes']}
                if m['key']=='h2h' and len(outcomes)==2 and all(e[x+'_team'] in outcomes for x in ['home','away']):
                    p,q=outcomes[e['home_team']],outcomes[e['away_team']]
                    if all(isinstance(v,(int,float)) and pd.notna(v) and v>1 and v<float('inf') for v in [p,q]):valid.append(dict(row,bookmaker=b['key'],decimal_odds_home=p,decimal_odds_away=q,market_updated_at=m.get('last_update') or b.get('last_update')))
        if valid:rows.append(row);quotes.extend(valid)
        else:excluded.append(dict(provider_event_id=e['id'],reason='No valid paired quotes'))
    out=pd.DataFrame(rows)
    if out.empty:raise ValueError('No verified matches with odds')
    if out.provider_event_id.duplicated().any() or out.duplicated(['fighter_home_id','fighter_away_id']).any():raise ValueError('Duplicate provider bookings require review')
    return out,pd.DataFrame(quotes),excluded


def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--card-csv',type=Path);g.add_argument('--event-html',type=Path);g.add_argument('--fetch-card',help='Upcoming UFCStats event URL; opens visible browser')
    p.add_argument('--event-url');p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--aliases',type=Path);args=p.parse_args()
    if args.event_html and not args.event_url:p.error('--event-url required with --event-html')
    if args.fetch_card:
        from urllib.parse import urlparse
        url=urlparse(args.fetch_card)
        if url.hostname not in ('ufcstats.com','www.ufcstats.com') or not url.path.startswith('/event-details/'):
            raise SystemExit('Supply an official UFCStats event-details URL')
        from ufc_predictor.data.browser import BrowserFetcher
        with BrowserFetcher() as browser: html=browser.get(args.fetch_card)
        raw=DATA_DIR/'upcoming';raw.mkdir(parents=True,exist_ok=True)
        (raw/(identifier(args.fetch_card)+'_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.html')).write_text(html,encoding='utf-8')
        card=parse_upcoming(html,args.fetch_card)
    else:
        card=pd.read_csv(args.card_csv) if args.card_csv else parse_upcoming(args.event_html.read_text(encoding='utf-8'),args.event_url)
    card=card.drop_duplicates(['fighter_home_id','fighter_away_id'])
    snapshot=json.loads(args.snapshot.read_text());now=pd.Timestamp(datetime.now(timezone.utc));collected=pd.Timestamp(snapshot['collected_at'])
    if collected>now or now-collected>pd.Timedelta(hours=24):raise SystemExit('Supply a current snapshot less than 24 hours old')
    dates=pd.to_datetime(card.ufc_event_date,utc=True)
    if (dates<=now).any():raise SystemExit('Card must be in the future')
    if dates.nunique()!=1:raise SystemExit('One verified event per run required')
    f=pd.read_parquet(PROCESSED_DIR/'fights.parquet');latest=pd.to_datetime(f.event_date,utc=True).max()
    if now-latest>pd.Timedelta(days=14):raise SystemExit('Refresh completed fight histories before inference; history exceeds 14 days old')
    fighters=pd.read_parquet(PROCESSED_DIR/'fighters.parquet');known=set(fighters.fighter_id)
    if not (set(card.fighter_home_id)|set(card.fighter_away_id)).issubset(known):raise SystemExit('New fighter IDs need profile ingestion before prediction')
    aliases=json.loads(args.aliases.read_text()).get('aliases',{}) if args.aliases else {}
    matched,quotes,excluded=match_quotes(card,snapshot,fighters,aliases)
    job=REPORT_DIR/'live_runs'/now.strftime('%Y%m%dT%H%M%S%fZ');job.mkdir(parents=True)
    matched.to_csv(job/'card.csv',index=False);quotes.to_csv(job/'quotes.csv',index=False)
    scripts=Path(__file__).resolve().parent
    run=subprocess.run([sys.executable,str(scripts/'predict_verified_card.py'),'--symmetric','--card',str(job/'card.csv'),'--quotes',str(job/'quotes.csv')],capture_output=True,text=True)
    if run.returncode:raise SystemExit(run.stderr)
    line=next(x for x in run.stdout.splitlines() if x.startswith('Saved: '));dest=Path(line.removeprefix('Saved: '))
    subprocess.run([sys.executable,str(scripts/'prospective_evaluation.py'),'lock',str(dest)],check=True)
    (job/'run.json').write_text(json.dumps(dict(prediction_directory=str(dest),matched_fights=len(matched),verified_card_fights=len(card),excluded=excluded,snapshot=str(args.snapshot),history_latest=str(latest),notes=['Partial card coverage explicitly recorded.','No API request or automatic history refresh performed; inputs are validated before prediction.','A new timestamped lock is created per run; prior predictions remain preserved.']),indent=2))
    print('Verified matches:',len(matched),'of',len(card),'Run:',job)

if __name__=='__main__':main()
