"""Resume a conservative cached scrape and export normalized Pandas tables."""
from contextlib import ExitStack
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import requests
from bs4 import BeautifulSoup
from ufc_predictor.config import RAW_DIR, PROCESSED_DIR, REPORT_DIR, UFCSTATS_BASE
from ufc_predictor.data.normalized import parse_event, parse_fight, parse_attributes, validate_page


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--start-year', type=int, default=2010)
    p.add_argument('--end-year', type=int, default=2026)
    p.add_argument('--max-events', type=int)
    p.add_argument('--delay', type=float, default=1.5)
    p.add_argument('--browser', action='store_true', help='Use a visible Chromium browser to load JavaScript pages')
    p.add_argument('--refresh-index', action='store_true', help='Refetch only the event index; reuse cached detail pages')
    p.add_argument('--refresh', action='store_true', help='Refetch selected pages instead of reusing valid cache')
    p.add_argument('--offline', action='store_true', help='Parse cached pages without network requests')
    args = p.parse_args()
    if args.delay < 1.5: p.error('delay must be at least 1.5 seconds')
    if args.start_year > args.end_year: p.error('start-year must not exceed end-year')
    if args.max_events is not None and args.max_events < 1: p.error('max-events must be positive')
    if args.offline and (args.refresh or args.refresh_index): p.error('--offline and --refresh cannot be combined')
    cache = RAW_DIR / 'html'
    cache.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers['User-Agent'] = 'ufc-fight-predictor-research/0.2'
    browser_fetcher = None
    last = 0.0
    def get(url):
        nonlocal last
        path = cache / (hashlib.sha256(url.encode()).hexdigest()+'.html')
        if path.exists() and not args.refresh and not (args.refresh_index and '/statistics/events/' in url):
            cached = path.read_text(encoding='utf-8')
            try:
                validate_page(cached, url)
            except ValueError:
                if args.offline: raise
                print(f'Ignoring invalid cached page: {url}', flush=True)
                path.unlink()
            else:
                return cached, datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
        if args.offline: raise FileNotFoundError(f'Page not cached: {url}')
        for attempt in range(3):
            time.sleep(max(0, args.delay-(time.monotonic()-last)))
            try:
                if browser_fetcher:
                    response_html = browser_fetcher.get(url)
                else:
                    response = session.get(url, timeout=30)
                    response.raise_for_status()
                    response_html = response.text
                last = time.monotonic()
                try:
                    validate_page(response_html, url)
                except ValueError as exc:
                    diagnostic = RAW_DIR / 'rejected_response.html'
                    diagnostic.write_text(response_html, encoding='utf-8')
                    raise SystemExit(f'{exc} Saved response to {diagnostic}. '
                                     'Open the event-index URL in your browser to check access. '
                                     'The rejected response has not been cached.') from exc
                path.write_text(response_html, encoding='utf-8')
                return response_html, datetime.now(timezone.utc).isoformat()
            except requests.RequestException:
                last = time.monotonic()
                if attempt == 2: raise
                time.sleep(2**attempt)
    with ExitStack() as stack:
        stack.callback(session.close)
        if args.browser and not args.offline:
            from ufc_predictor.data.browser import BrowserFetcher
            browser_fetcher = stack.enter_context(BrowserFetcher())
            print('Browser opened. Wait for UFCStats to load; complete any displayed check manually.', flush=True)
        html, _ = get(UFCSTATS_BASE+'/statistics/events/completed?page=all')
        soup = BeautifulSoup(html, 'lxml')
        urls = list(dict.fromkeys(a['href'] for a in soup.select('a[href]') if '/event-details/' in a['href']))
        if not urls: raise ValueError('Event index contains no event links')
        index_dates=[]
        for node in soup.select('.b-statistics__date'):
            try: index_dates.append(datetime.strptime(node.get_text(' ',strip=True), '%B %d, %Y').date())
            except ValueError: pass
        if not index_dates:
            raise SystemExit('Event index dates could not be parsed; no outputs overwritten.')
        oldest=min(index_dates)
        print(f'Index: {len(urls)} links; oldest listed date {oldest}',flush=True)
        if oldest.year > args.start_year:
            raise SystemExit(f'Index coverage starts at {oldest}, later than requested {args.start_year}. '
                             'Rerun with --browser --refresh-index. If the refreshed page remains incomplete, '
                             'export it for diagnosis. Existing data has not been overwritten.')

        events, fights, stats, fighters, attrs = [], [], [], {}, []
        today = datetime.now(timezone.utc).date().isoformat()
        for url in urls:
            html, _ = get(url)
            event, links = parse_event(html, url)
            year = int(event['event_date'][:4])
            if not args.start_year <= year <= args.end_year or event['event_date'] > today: continue
            events.append(event)
            for link in links:
                html, _ = get(link)
                fight, people, records = parse_fight(html, link, event)
                fights.append(fight)
                stats.extend(records)
                for person in people: fighters[person['fighter_id']] = person
            print(f"Parsed {event['event_name']}: {len(links)} fights", flush=True)
            if args.max_events and len(events) >= args.max_events: break
        for person in fighters.values():
            html, fetched = get(person['fighter_url'])
            attrs.append(parse_attributes(html, person, fetched))
        tables = {name:pd.DataFrame(rows) for name,rows in dict(events=events, fights=fights, fight_stats=stats, fighters=list(fighters.values()), fighter_attributes=attrs).items()}
        if not fights: raise ValueError('No fights selected; no outputs written')
        report = {'counts':{k:len(v) for k,v in tables.items()}, 'date_range':[min(e['event_date'] for e in events),max(e['event_date'] for e in events)], 'issues':[]}
        for name, keys in [('events',['event_id']),('fights',['fight_id']),('fighters',['fighter_id']),('fight_stats',['fight_id','fighter_id'])]:
            frame=tables[name]
            if not frame.empty and frame.duplicated(keys).any(): report['issues'].append(f'Duplicate keys in {name}')
        for fight in fights:
            records=[s for s in stats if s['fight_id']==fight['fight_id']]
            if {s['fighter_id'] for s in records} != {fight['fighter_a_id'],fight['fighter_b_id']}: report['issues'].append(f"Missing/mismatched statistics: {fight['fight_id']}")
            if fight['finish_round'] is None or fight['duration_seconds'] is None: report['issues'].append(f"Missing round/duration: {fight['fight_id']}")
            if fight['winner']=='unknown': report['issues'].append(f"Unknown result: {fight['fight_id']}")
        for record in stats:
            for prefix in ('sig_str','total_str','td'):
                landed,attempted=record[prefix+'_landed'],record[prefix+'_attempted']
                if landed is not None and attempted is not None and landed>attempted: report['issues'].append(f"Landed exceeds attempted: {record['fight_id']}")
        report['missingness']={k:v.isna().mean().to_dict() for k,v in tables.items()}
        report['results']=tables['fights'].winner.value_counts().to_dict()
        report['coverage_by_year']=tables['fights'].groupby(tables['fights'].event_date.str[:4]).agg(fights=('fight_id','size'), known_duration=('duration_seconds','count')).to_dict('index')
        REPORT_DIR.joinpath('data_quality.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        for name, frame in tables.items():
            frame.to_csv(PROCESSED_DIR / (name+'.csv'),index=False)
            frame.to_parquet(PROCESSED_DIR / (name+'.parquet'),index=False)
        print(json.dumps(report['counts'],indent=2))
        if report['issues']: raise SystemExit('Data quality issues detected; inspect reports/data_quality.json before training.')

if __name__ == '__main__': main()
