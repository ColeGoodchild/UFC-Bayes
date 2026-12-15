"""Read-only staging contract checks. No Odds API calls or credentials needed."""
import argparse
import json
import math
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import urlopen


class SmokeFailure(ValueError):
    pass


def check(base_url='http://127.0.0.1:8000',health_only=False,allow_empty=False,transport=None):
    parsed=urlsplit(base_url)
    if parsed.scheme not in ('http','https') or not parsed.netloc or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise SmokeFailure('Supply an HTTP(S) base URL without credentials, query, or fragment')
    base_url=base_url.rstrip('/')
    def request(path):
        if transport:return transport(path)
        try:
            with urlopen(base_url+path,timeout=3) as response:
                body=response.read()
                return json.loads(body) if path.startswith(('/api/','/health')) else body.decode()
        except (HTTPError,URLError,TimeoutError,ValueError,UnicodeError):
            raise SmokeFailure('Request failed for '+path) from None
    health=request('/health')
    if health.get('status')!='ok' or health.get('storage')!='sqlite':raise SmokeFailure('Health/storage contract failed')
    if health_only:return {'status':'passed','checks':['health']}
    cards=request('/api/cards')['cards']
    if not cards and not allow_empty:raise SmokeFailure('No locked cards available; staging import is incomplete')
    if 'OCTAGON' not in request('/'):raise SmokeFailure('Dashboard page missing')
    for path in ['/static/app.js','/static/style.css']:
        if not request(path).strip():raise SmokeFailure('Dashboard asset missing')
    total_fights=total_quotes=0
    for item in cards:
        key=item['card_id'];card=request('/api/cards/'+key)
        if card['model'] not in ['symmetric_age_logistic.joblib','audited_research_baseline_raw.joblib','pooled_breakdown_logistic','skills_strong_replace_rates']:raise SmokeFailure('Unexpected model version')
        for fight in card['fights']:
            home,away=fight['p_home'],fight['p_away']
            if not all(isinstance(p,(int,float)) and math.isfinite(p) and 0<=p<=1 for p in [home,away]) or abs(home+away-1)>1e-8:
                raise SmokeFailure('Invalid matchup probabilities')
        quotes=request('/api/cards/'+key+'/odds')['quotes']
        ids={f['provider_event_id'] for f in card['fights']}
        if len(ids)!=item['fights'] or len(ids)!=len(card['fights']):raise SmokeFailure('Fight count/identity mismatch')
        if card['status']=='dual_model_research':
            comparison=request('/api/cards/'+key+'/comparison')
            if comparison['status']!='frozen_research_comparison' or {r['provider_event_id'] for r in comparison['fights']}!=ids:raise SmokeFailure('Frozen model comparison missing')
            for row in comparison['fights']:
                if any(not isinstance(row['p_'+model+'_home'],(int,float)) or not 0<=row['p_'+model+'_home']<=1 for model in ['logistic','neural']):raise SmokeFailure('Invalid model comparison')
        for q in quotes:
            if q['provider_event_id'] not in ids or any(not isinstance(q[k],(int,float)) or not math.isfinite(q[k]) or q[k]<=1 for k in ['decimal_odds_home','decimal_odds_away']):
                raise SmokeFailure('Invalid bookmaker quotes')
        result=request('/api/cards/'+key+'/evaluation')
        if result['status'] not in ('scored','awaiting_results'):raise SmokeFailure('Invalid evaluation status')
        ev=request('/api/cards/'+key+'/ev')
        if {r['provider_event_id'] for r in ev['fights']}!=ids or ev['odds_format']!='decimal':raise SmokeFailure('EV source/identity mismatch')
        for row in ev['fights']:
            for values in [*row['models'].values(),*row['markets']]:
                for side in ['home','away']:
                    value=values[side]['ev_dollars']
                    if value is not None and (not isinstance(value,(int,float)) or not math.isfinite(value)):raise SmokeFailure('Nonfinite EV')
        total_fights+=len(card['fights']);total_quotes+=len(quotes)
    models=request('/api/models')['reports']
    if not {'symmetric_summary.json','final_holdout.json'}.issubset(models):raise SmokeFailure('Model evidence missing')
    ops=request('/api/operations')
    if ops['scheduler_enabled'] is not False:raise SmokeFailure('Unexpected scheduler state')
    return dict(status='passed',snapshots=len(cards),prediction_records=total_fights,quote_records=total_quotes,checks=['health','frontend','cards','probabilities','quotes','evaluation','model_evidence','operations'])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--base-url',default='http://127.0.0.1:8000')
    parser.add_argument('--health-only',action='store_true');parser.add_argument('--allow-empty',action='store_true')
    args=parser.parse_args()
    try:print(json.dumps(check(args.base_url,args.health_only,args.allow_empty),indent=2))
    except (SmokeFailure,KeyError,TypeError) as error:
        # Never print response bodies or complete connection URLs.
        raise SystemExit(str(error) if isinstance(error,SmokeFailure) else 'Response schema validation failed') from None


if __name__=='__main__':main()
