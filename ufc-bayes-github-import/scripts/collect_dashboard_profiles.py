"""Refresh known identity-linked source ledgers into a review queue, without changing predictions."""
import argparse,json,hashlib,sys
from datetime import datetime,timezone
from pathlib import Path
from urllib.parse import urlparse
import requests
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ufc_predictor.config import DATA_DIR
from ufc_predictor.insights.career_sources import parse_professional_ledger


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source-directory',type=Path,help='Read browser-saved tapology_<URL-slug>.html instead of downloading');args=parser.parse_args()
    approved=json.loads((DATA_DIR/'external/dashboard_fighter_context.json').read_text())
    dest=DATA_DIR/'external/profile_reviews'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');dest.mkdir(parents=True)
    result=[]
    for p in approved['profiles']:
        sources=[s['url'] for s in p['sources'] if urlparse(s['url']).hostname=='www.tapology.com' and '/fighters/' in s['url']]
        if len(set(sources))!=1:continue
        url=sources[0];entry=dict(fighter_id=p['fighter_id'],fighter_name=p['fighter_name'],source_url=url,observed_at=datetime.now(timezone.utc).isoformat())
        try:
            if args.source_directory:html=(args.source_directory/('tapology_'+url.rsplit('/',1)[-1]+'.html')).read_text()
            else:
                response=requests.get(url,timeout=(10,20));response.raise_for_status();html=response.text
            entry.update(parse_professional_ledger(html,url));entry['source_sha256']=hashlib.sha256(html.encode()).hexdigest()
            entry['record_changed']=any(entry['record'][key]!=p.get('pro_'+key) for key in ['wins','losses','draws','no_contests'])
        except (requests.RequestException,OSError,ValueError) as e:entry.update(validation_status='rejected',reason=str(e))
        result.append(entry);print(p['fighter_name'],entry['validation_status'],flush=True)
    (dest/'candidates.json').write_text(json.dumps(result,indent=2));print('Review queue:',dest)
    print('Cross-check changed totals, identities and measurements against independent/official sources before updating dashboard_fighter_context.json. Collection does not publish pending entries.')

if __name__=='__main__':main()
