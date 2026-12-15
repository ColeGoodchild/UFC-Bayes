"""Discover news for review or lock reviewed context; never places bets."""
import argparse,json
from datetime import datetime,timezone
from pathlib import Path
import xml.etree.ElementTree as ET
from ufc_predictor.config import REPORT_DIR,DATA_DIR
from ufc_predictor.evaluation.fight_day import lock_context


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True)
    d=sub.add_parser('discover');d.add_argument('--query',required=True)
    l=sub.add_parser('lock');l.add_argument('--context',type=Path,required=True);l.add_argument('--paper-lock',type=Path,required=True)
    args=p.parse_args()
    if args.action=='lock':
        print('Saved fight-day lock:',lock_context(args.paper_lock,args.context,REPORT_DIR/'fight_day'));return
    import requests
    now=datetime.now(timezone.utc);dest=DATA_DIR/'fight_context'/'discovery'/now.strftime('%Y%m%dT%H%M%S%fZ');dest.mkdir(parents=True)
    # Search results are leads only. Do not infer injuries/withdrawals from keywords.
    query=args.query+' (injury OR replacement OR withdrawal OR weigh-in OR cancelled)'
    try:
        r=requests.get('https://www.bing.com/search',params={'q':query,'format':'rss'},timeout=(10,25));r.raise_for_status()
        (dest/'search.xml').write_bytes(r.content)
        entries=[dict(title=e.findtext('title'),url=e.findtext('link'),snippet=e.findtext('description'),reviewed=False) for e in ET.fromstring(r.content).findall('.//item')]
        result=dict(collected_at=now.isoformat(),query=query,status='review_required',candidates=entries)
    except (requests.RequestException,ET.ParseError):
        result=dict(collected_at=now.isoformat(),query=query,status='discovery_failed_no_health_or_card_conclusion',candidates=[])
    (dest/'candidates.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));print('Saved:',dest)

if __name__=='__main__':main()
