"""Identity-first current quote matching, with explicit rejected-row evidence."""
import math,re,unicodedata
from datetime import datetime,timezone
import pandas as pd
from .fight_day import utc


def normalize(value):
    return re.sub('[^a-z0-9]','',unicodedata.normalize('NFKD',str(value)).encode('ascii','ignore').decode().lower())


def match_current(pred,snapshot,aliases,event_start,now=None):
    now=utc(now or datetime.now(timezone.utc));collected=utc(snapshot['collected_at']);start=utc(event_start)
    if now>=start or collected>=start or collected>now:raise ValueError('Snapshot/review must precede card start and not be future-dated')
    if now-collected>pd.Timedelta(hours=1):raise ValueError('Snapshot older than one hour; collect a new snapshot')
    index={};pairs={}
    for r in pred.to_dict('records'):
        pair=frozenset([r['fighter_home_id'],r['fighter_away_id']])
        if pair in pairs:raise ValueError('Duplicate verified pair')
        pairs[pair]=r
        for side in ['home','away']:
            for name in [r['fighter_'+side],r.get('provider_'+side+'_name',r['fighter_'+side])]:
                index.setdefault(normalize(name),set()).add(r['fighter_'+side+'_id'])
    for alias,canonical in aliases.items():
        matches=index.get(normalize(canonical),set())
        if len(matches)==1:index.setdefault(normalize(alias),set()).update(matches)
    quotes=[];audit=[];seen=set()
    for e in snapshot['events']:
        names=[e['home_team'],e['away_team']];matches=[index.get(normalize(n),set()) for n in names]
        if any(len(m)!=1 for m in matches):
            audit.append(dict(provider_event_id=e['id'],home=names[0],away=names[1],status='outside_card_or_unresolved_name'));continue
        ids=[next(iter(m)) for m in matches];p=pairs.get(frozenset(ids))
        if p is None:
            audit.append(dict(provider_event_id=e['id'],home=names[0],away=names[1],status='pair_not_on_verified_card'));continue
        if abs((utc(e['commence_time']).date()-pd.Timestamp(p['ufc_event_date']).date()).days)>1:
            audit.append(dict(provider_event_id=e['id'],home=names[0],away=names[1],status='event_date_mismatch'));continue
        if p['provider_event_id'] in seen:raise ValueError('Multiple provider listings for verified pair; review required')
        seen.add(p['provider_event_id']);mapped=0
        for book in e.get('bookmakers',[]):
            if book['key'] not in ['draftkings','fanduel']:continue
            for market in book.get('markets',[]):
                if market['key']!='h2h':continue
                record=dict(provider_event_id=p['provider_event_id'],snapshot_provider_event_id=e['id'],bookmaker=book['key'],home=names[0],away=names[1])
                try:
                    outcomes=market['outcomes'];prices={o['name']:float(o['price']) for o in outcomes}
                    if len(outcomes)!=2 or set(prices)!=set(names) or any(not math.isfinite(x) or x<=1 for x in prices.values()):raise ValueError('invalid_paired_prices')
                    updated=utc(market.get('last_update') or book['last_update'])
                    if updated>collected or now-updated>pd.Timedelta(hours=1):raise ValueError('stale_or_future_quote')
                    price_by_id={ids[i]:prices[names[i]] for i in range(2)}
                    a=price_by_id[p['fighter_home_id']];b=price_by_id[p['fighter_away_id']]
                    if 1/a+1/b<1-1e-10:raise ValueError('underround_requires_review')
                except (KeyError,TypeError,ValueError) as error:
                    audit.append(dict(**record,status='rejected_quote',reason=str(error)));continue
                quotes.append(dict(**record,decimal_odds_home=a,decimal_odds_away=b,market_p_home=(1/a)/(1/a+1/b),odds_collected_at=snapshot['collected_at'],market_updated_at=updated.isoformat(),provider_order_reversed=ids[0]!=p['fighter_home_id']))
                mapped+=1
        audit.append(dict(provider_event_id=p['provider_event_id'],snapshot_provider_event_id=e['id'],home=names[0],away=names[1],status='matched' if mapped else 'no_valid_designated_bookmaker',quote_count=mapped))
    for p in pairs.values():
        if p['provider_event_id'] not in seen:audit.append(dict(provider_event_id=p['provider_event_id'],status='verified_fight_missing_from_snapshot'))
    frame=pd.DataFrame(quotes)
    if not frame.empty and frame.duplicated(['provider_event_id','bookmaker']).any():raise ValueError('Duplicate bookmaker market')
    return frame,pd.DataFrame(audit)
