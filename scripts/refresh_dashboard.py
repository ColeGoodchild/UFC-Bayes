"""Verify an official card, forecast with audited data, and import an immutable research snapshot."""
import argparse,hashlib,json,os,re,sys,unicodedata
from datetime import datetime,timezone
from pathlib import Path
from urllib.parse import urlparse
from zoneinfo import ZoneInfo
import joblib,numpy as np,pandas as pd,requests
from bs4 import BeautifulSoup
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ufc_predictor.config import DATA_DIR,PROCESSED_DIR,REPORT_DIR,MODEL_DIR
from ufc_predictor.features.asof import build_snapshots,STAT_KEYS
from ufc_predictor.features.detailed_round_history import add_detailed_features
from ufc_predictor.storage.database import Database

ALIASES={'Timothy Cuamba':'Timmy Cuamba','Cristian Pérez':'Cristian Perez Gonzalez','Cristian Perez':'Cristian Perez Gonzalez','Su Young You':'SuYoung You'}
QUOTE_COLUMNS=['provider_event_id','fighter_home','fighter_away','bookmaker','decimal_odds_home','decimal_odds_away','market_p_home','probability_difference_home','odds_collected_at','market_updated_at']
def norm(s):return re.sub('[^a-z0-9]','',unicodedata.normalize('NFKD',s).encode('ascii','ignore').decode().lower())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def fetch(url):
    if urlparse(url).hostname not in ['ufc.com','www.ufc.com','jp.ufc.com']:raise ValueError('Use an official UFC URL')
    r=requests.get(url,timeout=(10,30));r.raise_for_status();return r.text

def parse_card(html,url):
    s=BeautifulSoup(html,'html.parser');node=s.select_one('.c-hero__headline-suffix[data-timestamp]')
    if node is None:raise ValueError('Official event date unavailable; stop rather than guess')
    when=datetime.fromtimestamp(int(node['data-timestamp']),timezone.utc)
    day=when.astimezone(ZoneInfo('America/New_York')).date().isoformat()
    title=s.title.get_text().split('|')[0].strip();rows=[]
    for bout in s.select('.c-listing-fight'):
        corners=bout.select('.c-listing-fight__corner-name a')
        if len(corners)!=2:raise ValueError('Incomplete official matchup; review card')
        names=[' '.join(x.stripped_strings) for x in corners]
        if any(not x for x in names):raise ValueError('Unnamed fighter; review card')
        rows.append(dict(fighter_home=names[0],fighter_away=names[1],home_profile_url=corners[0]['href'],away_profile_url=corners[1]['href'],official_bout_id=bout.get('data-fmid'),weight_class=bout.select_one('.c-listing-fight__class-text').get_text(strip=True),scheduled_rounds=5 if not rows or 'title' in bout.select_one('.c-listing-fight__class-text').get_text(strip=True).lower() else 3))
    if not rows or len({frozenset([norm(x['fighter_home']),norm(x['fighter_away'])]) for x in rows})!=len(rows):raise ValueError('Missing or duplicate official fights')
    # Five rounds for the first listed main event; title bouts beyond it require explicit review.
    return dict(event_date=day,event_name=title,event_start=when.isoformat(),source_url=url,rows=rows)

def next_url():
    html=fetch('https://www.ufc.com/events');s=BeautifulSoup(html,'html.parser');today=datetime.now(ZoneInfo('America/New_York')).date();choices=[]
    for a in s.select('a[href]'):
        href=a['href'];m=re.search(r'/event/.*?(january|february|march|april|may|june|july|august|september|october|november|december)-(\d{1,2})-(\d{4})',href)
        if m:
            day=datetime.strptime(' '.join(m.groups()),'%B %d %Y').date()
            if day>today:choices.append((day,'https://www.ufc.com'+href if href.startswith('/') else href))
    if not choices:raise ValueError('No dated upcoming official event found; provide --event-url')
    return min(choices)[1]

def refresh(args):
    now=datetime.now(timezone.utc);url=args.event_url or next_url()
    html=args.card_html.read_text(encoding='utf-8') if args.card_html else fetch(url)
    card=parse_card(html,url);day=pd.Timestamp(card['event_date'])
    if pd.Timestamp(now)>=pd.Timestamp(day,tz='UTC'):raise ValueError('Only cards before event-date midnight UTC can be frozen')
    model_config_path=MODEL_DIR/'dashboard_main.json'
    if model_config_path.exists():
        main=json.loads(model_config_path.read_text());model_path=MODEL_DIR/'dashboard_main.joblib';bundle=joblib.load(model_path)
        if sha(model_path)!=main['model_sha256']:raise ValueError('Main model hash mismatch')
        source=DATA_DIR/'notebook/detailed_rounds';data_path=source/'matchup_features.parquet'
        for name,digest in main['source_data_sha256'].items():
            if sha(source/name)!=digest:raise ValueError('Main model/data mismatch; rebuild and explicitly promote before forecasting')
        f=pd.read_parquet(source/'fight_history_full.parquet');rounds=pd.read_parquet(source/'fighter_rounds_full.parquet')
        stats=rounds.groupby(['fight_id','fighter_id'])[STAT_KEYS].agg(lambda x:x.sum(min_count=len(x))).reset_index()
        pairs=pd.concat([f[['fight_id','fighter_a_id']].rename(columns={'fighter_a_id':'fighter_id'}),f[['fight_id','fighter_b_id']].rename(columns={'fighter_b_id':'fighter_id'})]);stats=pairs.merge(stats,on=['fight_id','fighter_id'],how='left',validate='one_to_one')
        source_files=[source/'fight_history_full.parquet',source/'fighter_rounds_full.parquet',data_path]
        model_name=main['model_name'];model_status='dashboard_main_research';model_notes=['User-promoted pooled-breakdown logistic model; raw probabilities, matching its development comparison.']
    else:
        latest=json.loads((REPORT_DIR/'audit_revalidation_latest.json').read_text());model_path=REPORT_DIR/latest['report_directory']/'audited_research_model.joblib';bundle=joblib.load(model_path)
        source=DATA_DIR/'notebook';data_path=source/'matchup_features.parquet'
        if sha(data_path)!=bundle['data_sha256']:raise ValueError('Audited model/data mismatch')
        f=pd.read_parquet(source/'audited_fights.parquet');stats=pd.read_parquet(source/'fighter_fight_totals.parquet');rounds=None
        source_files=[source/'audited_fights.parquet',source/'fighter_fight_totals.parquet',data_path];model_name='audited_research_baseline_raw.joblib';model_status='audited_research_candidate_not_promoted';model_notes=['Raw baseline; calibrator not applied.']
    if pd.Timestamp(bundle['train_end'])>=day:raise ValueError('Training cutoff must precede card')
    f=f[pd.to_datetime(f.event_date)<day].copy();f.loc[f.method.str.startswith('TKO',na=False),'method']='KO/TKO';stats=stats[stats.fight_id.isin(f.fight_id)]
    fighters=pd.read_parquet(PROCESSED_DIR/'fighters.parquet')
    if rounds is not None:
        fighters=pd.concat([fighters,pd.read_csv(source/'fighter_names_all.csv')],ignore_index=True).drop_duplicates('fighter_id')
    index={}
    for x in fighters.to_dict('records'):index.setdefault(norm(x['fighter_name']),[]).append(x)
    attrs=pd.read_parquet(PROCESSED_DIR/'fighter_attributes.parquet').set_index('fighter_id');dob=pd.to_datetime(attrs.dob,errors='coerce')
    snapshot_path=args.snapshot
    if args.collect_odds:
        from collect_odds_api import collect
        snapshot_path=collect(os.environ.get('ODDS_API_KEY'),'us',DATA_DIR/'odds_api')
    if snapshot_path is None:
        candidates=sorted((DATA_DIR/'odds_api').glob('*.json'))
        snapshot_path=candidates[-1] if candidates else None
    snapshot=json.loads(snapshot_path.read_text()) if snapshot_path else {'events':[],'collected_at':None}
    if snapshot['collected_at'] and (pd.Timestamp(snapshot['collected_at']).tzinfo is None or pd.Timestamp(snapshot['collected_at'])>pd.Timestamp(now)):raise ValueError('Snapshot timestamp must be aware and not in the future')
    rows=[];quotes=[];pending=[];empty=[]
    for bout in card['rows']:
        row=dict(**bout,ufc_event_date=card['event_date'],event_name=card['event_name'],verification_source=url,verified_at=now.isoformat(),odds_collected_at=None)
        for side in ['home','away']:
            name=ALIASES.get(row['fighter_'+side],row['fighter_'+side]);matches=index.get(norm(name),[])
            if len(matches)>1:raise ValueError('Ambiguous fighter identity: '+name)
            row['fighter_'+side]=matches[0]['fighter_name'] if matches else name
            # Scoped official-profile identity; never impersonates a UFCStats ID.
            row['fighter_'+side+'_id']=matches[0]['fighter_id'] if matches else 'ufccom_'+hashlib.sha256(row[side+'_profile_url'].encode()).hexdigest()[:24]
            row[side+'_identity_status']='matched_history' if matches else 'official_profile_no_matched_history'
        wanted={norm(row['fighter_home']),norm(row['fighter_away'])};events=[]
        for e in snapshot['events']:
            names={norm(ALIASES.get(e.get(side+'_team',''),e.get(side+'_team',''))) for side in ['home','away']}
            when=pd.Timestamp(e['commence_time']).tz_convert('America/New_York').date()
            if names==wanted and when.isoformat()==card['event_date']:events.append(e)
        if len(events)>1:raise ValueError('Multiple provider events match official pair')
        row['provider_event_id']=events[0]['id'] if events else 'ufccom_'+hashlib.sha256((url+'|'+str(bout['official_bout_id'])).encode()).hexdigest()[:32]
        if events:
            e=events[0];row['provider_commence_time']=e['commence_time']
            for book in e.get('bookmakers',[]):
                for market in book.get('markets',[]):
                    if market.get('key')!='h2h' or len(market.get('outcomes',[]))!=2:continue
                    prices={norm(ALIASES.get(o['name'],o['name'])):o['price'] for o in market['outcomes']}
                    if set(prices)!=wanted or not all(isinstance(x,(int,float)) and np.isfinite(x) and x>1 for x in prices.values()):continue
                    a,b=prices[norm(row['fighter_home'])],prices[norm(row['fighter_away'])]
                    quotes.append(dict(provider_event_id=row['provider_event_id'],fighter_home=row['fighter_home'],fighter_away=row['fighter_away'],bookmaker=book['key'],decimal_odds_home=a,decimal_odds_away=b,market_p_home=(1/a)/(1/a+1/b),odds_collected_at=snapshot['collected_at'],market_updated_at=market.get('last_update') or book.get('last_update')))
            if any(q['provider_event_id']==row['provider_event_id'] for q in quotes):row['odds_collected_at']=snapshot['collected_at']
        fid='query_'+row['provider_event_id'];pending.append(dict(fight_id=fid,event_date=card['event_date'],fighter_a_id=row['fighter_home_id'],fighter_b_id=row['fighter_away_id'],winner='no_contest',method=None,duration_seconds=np.nan))
        for side in ['home','away']:empty.append(dict(fight_id=fid,fighter_id=row['fighter_'+side+'_id'],**{k:np.nan for k in STAT_KEYS}))
        rows.append(row)
    history_fights=pd.concat([f,pd.DataFrame(pending)],ignore_index=True)
    history=build_snapshots(history_fights,pd.concat([stats,pd.DataFrame(empty)],ignore_index=True));result=[];features=[]
    detailed=None
    if rounds is not None:
        detailed,_=add_detailed_features(pd.DataFrame(pending)[['fight_id']],history_fights,rounds[rounds.fight_id.isin(f.fight_id)])
        detailed=detailed.set_index('fight_id')
    for row in rows:
        h=history[history.fight_id.eq('query_'+row['provider_event_id'])].set_index('fighter_id');a,b=h.loc[row['fighter_home_id']],h.loc[row['fighter_away_id']]
        x={c:a[c[5:]]-b[c[5:]] for c in bundle['feature_columns'] if c.startswith('diff_pre_')}
        birthday_a=dob.get(row['fighter_home_id'],pd.NaT);birthday_b=dob.get(row['fighter_away_id'],pd.NaT)
        x['diff_age']=(birthday_b-birthday_a).days/365.2425 if pd.notna(birthday_a) and pd.notna(birthday_b) else np.nan
        if detailed is not None:x.update(detailed.loc['query_'+row['provider_event_id']].to_dict())
        missing=set(bundle['feature_columns'])-set(x)
        if missing:raise ValueError('Missing forecast feature builders: '+str(sorted(missing)))
        X=pd.DataFrame([x],columns=bundle['feature_columns']);p=float(bundle['model'].probability(X)[0]);reverse=float(1-bundle['model'].probability(-X)[0]);assert abs(p-reverse)<1e-10
        q=[v for v in quotes if v['provider_event_id']==row['provider_event_id']];market=float(np.median([v['market_p_home'] for v in q])) if q else np.nan
        dates=[v for v in [a.history_latest_date,b.history_latest_date] if pd.notna(v)]
        result.append(dict(**row,predicted_at=now.isoformat(),p_home=p,p_away=1-p,market_p_home_median=market,difference_pp=100*(p-market),bookmakers=len(q),home_observed_fights=int(a.pre_observed_fights),away_observed_fights=int(b.pre_observed_fights),latest_history_date=str(max(dates).date()) if dates else None,model_train_end=bundle['train_end'],order_sensitivity_pp=100*abs(p-reverse),research_only=True))
        features.append(dict(provider_event_id=row['provider_event_id'],**x))
        for v in q:v['probability_difference_home']=p-v['market_p_home']
    pred=pd.DataFrame(result);q=pd.DataFrame(quotes,columns=QUOTE_COLUMNS)
    manifest=dict(official_card_mode='saved_official_html' if args.card_html else 'live_official_html',model_name=model_name,model_sha256=sha(model_path),predicted_at=now.isoformat(),feature_columns=bundle['feature_columns'],history_max_date=str(f.event_date.max()),status=model_status,cohort='corrected_model_research_v1',source_sha256={str(p.relative_to(DATA_DIR)):sha(p) for p in source_files},reviewed_aliases=ALIASES,official_card_sha256=hashlib.sha256(html.encode()).hexdigest(),odds_snapshot_sha256=sha(snapshot_path) if snapshot_path else None,notes=model_notes+['Research forecast; no established profitability or stake recommendation.','Exact reviewed aliases only; unmatched official fighters retain scoped IDs and zero observed history.','No-price fights remain included; missing prices never become synthetic odds.','Existing legacy paper cohort is separate.'])
    csv=pred.to_csv(index=False).encode();qcsv=q.to_csv(index=False).encode();m=json.dumps(manifest,indent=2).encode();digest=hashlib.sha256(csv+qcsv+m).hexdigest()
    target=REPORT_DIR/'prospective'/digest
    dest=REPORT_DIR/('.refresh_pending_'+digest);dest.mkdir(parents=True,exist_ok=False)
    for name,blob in [('card_predictions.csv',csv),('bookmaker_comparison.csv',qcsv),('prediction_manifest.json',m)]: (dest/name).write_bytes(blob)
    cfg=dict(lock_id=digest,locked_at=now.isoformat(),n=len(pred),candidate=manifest['model_name'],model_sha256=manifest['model_sha256'],prediction_time=now.isoformat(),status=manifest['status'],cohort=manifest['cohort'])
    (dest/'lock.json').write_text(json.dumps(cfg,indent=2));(dest/'official_card.html').write_text(html);pd.DataFrame(features).to_csv(dest/'pre_fight_features.csv',index=False)
    pred[['provider_event_id','fighter_home_id','fighter_away_id','fighter_home','fighter_away']].assign(result='',result_observed_at='',result_source_url='').to_csv(dest/'results_template.csv',index=False)
    target.parent.mkdir(parents=True,exist_ok=True);dest.rename(target);dest=target
    db=Database(os.environ.get('UFC_DATABASE_PATH') or REPORT_DIR/'dashboard.sqlite3');db.import_reports(REPORT_DIR)
    from build_fight_insights import main as build_insights
    build_insights()
    status=dict(updated_at=now.isoformat(),event_date=card['event_date'],event_name=card['event_name'],fights=len(pred),quoted_fights=int(pred.bookmakers.gt(0).sum()),quotes=len(q),snapshot_collected_at=snapshot['collected_at'],card_id=digest,research_only=True)
    (REPORT_DIR/'dashboard_refresh_status.json').write_text(json.dumps(status,indent=2));print(json.dumps(status,indent=2));print(pred[['fighter_home','fighter_away','p_home','home_observed_fights','away_observed_fights']].to_string(index=False));return dest

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--event-url');p.add_argument('--card-html',type=Path);p.add_argument('--snapshot',type=Path);p.add_argument('--collect-odds',action='store_true',help='One budget-guarded US h2h request; requires ODDS_API_KEY')
    try:refresh(p.parse_args())
    except (ValueError,requests.RequestException) as e:raise SystemExit(str(e)) from None
if __name__=='__main__':main()
