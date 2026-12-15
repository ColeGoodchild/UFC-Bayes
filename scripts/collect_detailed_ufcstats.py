"""Resume UFCStats collection in visible Chromium; retain both round tables."""
import argparse,hashlib,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
from urllib.parse import urljoin
import pandas as pd,requests
from bs4 import BeautifulSoup
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ufc_predictor.config import DATA_DIR,RAW_DIR,REPORT_DIR
from ufc_predictor.data.normalized import parse_event,parse_fight,validate_page
from ufc_predictor.data.detailed_rounds import parse_detailed_rounds,validate_rows


def discover_event_urls(html,start_year):
    """Use explicit index dates to avoid opening every old event for recent runs."""
    links=[]
    for a in BeautifulSoup(html,'lxml').select('a[href]'):
        url=urljoin('http://ufcstats.com',a['href'])
        if '/event-details/' not in url:continue
        row=a.find_parent('tr');date=row.find(class_='b-statistics__date') if row else None
        if date:
            try:
                if datetime.strptime(date.get_text(' ',strip=True),'%B %d, %Y').year<start_year:continue
            except ValueError:pass  # Unknown markup falls back to full event parsing.
        links.append(url)
    return list(dict.fromkeys(links))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--browser',action='store_true');p.add_argument('--offline',action='store_true');p.add_argument('--delay',type=float,default=1.5);p.add_argument('--start-year',type=int,default=1993);p.add_argument('--max-fights',type=int);p.add_argument('--browser-timeout',type=int,default=90,help='Seconds to allow navigation/loading in the visible browser');args=p.parse_args()
    if args.delay<1.5:p.error('Minimum delay is 1.5 seconds')
    if not 1993<=args.start_year<=datetime.now(timezone.utc).year:p.error('start-year must be between 1993 and current year')
    if args.max_fights is not None and args.max_fights<1:p.error('max-fights must be positive')
    if args.browser_timeout<10:p.error('browser-timeout must be at least 10 seconds')
    cache=RAW_DIR/'detailed_html';cache.mkdir(parents=True,exist_ok=True);dest=DATA_DIR/'external/official_rounds';dest.mkdir(parents=True,exist_ok=True)
    session=requests.Session();session.headers['User-Agent']='ufc-fight-predictor-research/0.3';browser=None;last=0;failures=[];completed=0;downloaded=0;cached_count=0;expected=0;status='incomplete';events_done=0;expected_urls=[]
    def get(url,refresh=False):
        nonlocal last
        path=cache/(hashlib.sha256(url.encode()).hexdigest()+'.html')
        if path.exists() and (not refresh or args.offline):
            html=path.read_text(encoding='utf-8');validate_page(html,url);return html
        if args.offline:raise FileNotFoundError('Uncached UFCStats page: '+url)
        time.sleep(max(0,args.delay-(time.monotonic()-last)))
        if browser:
            try:
                html=browser.get(url)
                if '/fight-details/' in url:
                    buttons=browser.page.get_by_text('Per round',exact=True)
                    for i in reversed(range(buttons.count())):
                        button=buttons.nth(i)
                        if button.is_visible():button.click()
                    html=browser.page.content()
            except Exception as exc:
                # Convert transport failures into a resumable stop; parser errors
                # below retain their validation-specific handling.
                raise RuntimeError('Chromium could not load '+url+': '+str(exc)) from exc
        else:
            response=session.get(url,timeout=(10,30));response.raise_for_status();html=response.text
        last=time.monotonic();validate_page(html,url);temp=path.with_suffix('.tmp');temp.write_text(html,encoding='utf-8');temp.replace(path);return html
    try:
        if args.browser and not args.offline:
            from ufc_predictor.data.browser import BrowserFetcher
            browser=BrowserFetcher(timeout_seconds=args.browser_timeout);browser.__enter__()
            print('Visible Chromium opened. Leave it open; checkpoint progress appears below.',flush=True)
        index_url='http://ufcstats.com/statistics/events/completed?page=all';events=discover_event_urls(get(index_url,refresh=True),args.start_year)
        if not events:raise ValueError('No completed event links for scope; existing data retained')
        print('Index found',len(events),'candidate events since',args.start_year,flush=True)
        for url in events:
            event,links=parse_event(get(url,refresh=True),url)
            if int(event['event_date'][:4])<args.start_year or event['event_date']>datetime.now(timezone.utc).date().isoformat():continue
            if not links:raise ValueError('Completed event has no fight links: '+url)
            expected+=len(links);expected_urls.extend(links)
            print('Event:',event['event_date'],event['event_name'],'—',len(links),'fights',flush=True)
            for link in links:
                marker=dest/(link.rstrip('/').split('/')[-1]+'.json')
                if marker.exists():
                    cached=json.loads(marker.read_text());validate_rows(cached['rounds'],cached['fight'])
                    if cached['source_url']!=link:raise ValueError('Cached fight URL mismatch')
                    completed+=1;cached_count+=1
                else:
                    try:
                        page=get(link);fight,people,_=parse_fight(page,link,event,include_stats=False);rows=parse_detailed_rounds(page,fight)
                        payload=dict(fight=fight,fighters=people,rounds=json.loads(pd.DataFrame(rows).to_json(orient='records')),source_url=link,observed_at=datetime.now(timezone.utc).isoformat(),html_sha256=hashlib.sha256(page.encode()).hexdigest(),source='direct_ufcstats')
                        temp=marker.with_suffix('.tmp');temp.write_text(json.dumps(payload,indent=2,allow_nan=False));temp.replace(marker);completed+=1;downloaded+=1
                        print('  Saved',marker.name,len(rows),'fighter-round rows; total complete:',completed,flush=True)
                    except ValueError as e:
                        if any(word in str(e).lower() for word in ['round','count','breakdown']):
                            failures.append(dict(fight_url=link,reason=str(e)));print('  Rejected',link,str(e),flush=True);continue
                        raise
                if args.max_fights and completed>=args.max_fights:status='limited_run';break
            if status=='limited_run':break
            events_done+=1
            print('  Progress:',completed,'complete,',downloaded,'new,',cached_count,'cached',flush=True)
        if status!='limited_run':status='completed_with_rejections' if failures else 'completed_selected_scope'
    except KeyboardInterrupt:
        status='interrupted';print('\nStopped by Ctrl+C; completed fight checkpoints retained.',flush=True)
    except (requests.RequestException,ValueError,FileNotFoundError,RuntimeError) as e:
        failures.append(dict(stage='collection',reason=str(e)));print('Collection stopped:',str(e),flush=True)
    finally:
        try:
            if browser:browser.__exit__(None,None,None)
        finally:
            session.close()
            report=dict(created_at=datetime.now(timezone.utc).isoformat(),status=status,start_year=args.start_year,completed_cached_fights=completed,newly_downloaded_fights=downloaded,reused_cached_fights=cached_count,enumerated_fights=expected,completed_events=events_done,enumerated_fight_urls=list(dict.fromkeys(expected_urls)),failures=failures,resumable=True,all_site_collection_complete=(status=='completed_selected_scope' and args.start_year==1993 and expected>0 and completed==expected),scope='All listed completed UFCStats events since requested start year, excluding future dates. Both fighters and both per-round tables per fight.')
            (REPORT_DIR/'detailed_ufcstats_collection.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='enumerated_fight_urls'},indent=2))
    if status not in ['completed_selected_scope','limited_run']:raise SystemExit(130 if status=='interrupted' else 1)
if __name__=='__main__':main()
