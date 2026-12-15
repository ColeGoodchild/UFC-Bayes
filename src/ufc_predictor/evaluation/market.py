"""Descriptive bookmaker benchmark, separately locked from model studies."""
import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
from ufc_predictor.evaluation.shadow import verify_card,utc_time,checked_json,load_score

BOOKMAKER='draftkings'
QUOTE_COLUMNS=['provider_event_id','fighter_home_id','fighter_away_id','odds_collected_at',
               'market_updated_at','decimal_odds_home','decimal_odds_away','bookmaker']


def benchmark_rows(pred,quotes,locked_at):
    if not set(QUOTE_COLUMNS).issubset(quotes):raise ValueError('Missing quote provenance')
    q=quotes.loc[quotes.bookmaker.eq(BOOKMAKER),QUOTE_COLUMNS].copy()
    if q.empty or q.isna().any().any() or q.provider_event_id.duplicated().any():raise ValueError('Missing or duplicate designated bookmaker quotes')
    if not set(q.provider_event_id).issubset(pred.provider_event_id):raise ValueError('Unknown quote IDs')
    for col in ['decimal_odds_home','decimal_odds_away']:
        if not np.isfinite(q[col]).all() or not q[col].gt(1).all():raise ValueError('Invalid decimal price')
    collected=q.odds_collected_at.map(utc_time);updated=q.market_updated_at.map(utc_time)
    time=utc_time(locked_at)
    if ((updated>collected)|(collected>time)|((time-updated)>pd.Timedelta(hours=24))).any():raise ValueError('Unavailable or stale quote at benchmark registration')
    joined=pred[['provider_event_id','fighter_home_id','fighter_away_id']].merge(q,on='provider_event_id',how='left',suffixes=('_forecast',''),validate='one_to_one')
    covered=joined.bookmaker.notna()
    for side in ['home','away']:
        if not joined.loc[covered,f'fighter_{side}_id'].eq(joined.loc[covered,f'fighter_{side}_id_forecast']).all():raise ValueError('Quote identity mismatch')
    joined['market_covered']=covered
    implied=1/joined.decimal_odds_home+1/joined.decimal_odds_away
    joined['market_p_home']=(1/joined.decimal_odds_home)/implied
    joined['overround']=implied-1
    joined['market_favorite']=np.where(covered,np.where(joined.market_p_home>=.5,'home','away'),'uncovered')
    return joined


def register_benchmark(card,quotes,now=None):
    card=Path(card);pred,manifest=verify_card(card);time=utc_time(now or datetime.now(timezone.utc))
    if not utc_time(manifest['locked_at'])<=time<pd.to_datetime(pred.ufc_event_date,utc=True).min():raise ValueError('Benchmark must be registered before event day and after forecasts')
    dest=card/'market_benchmark'
    if dest.exists():raise ValueError('Benchmark already locked; never overwrite or shop bookmakers')
    rows=benchmark_rows(pred,quotes,time)
    covered=rows.market_covered
    if (rows.loc[covered,'odds_collected_at'].map(utc_time)>utc_time(manifest['locked_at'])).any():raise ValueError('Quote collected after paired forecast lock')
    dest.mkdir();quotes[QUOTE_COLUMNS].to_csv(dest/'source_quotes.csv',index=False);rows.to_csv(dest/'market_probabilities.csv',index=False)
    metadata=dict(bookmaker=BOOKMAKER,registered_at=time.isoformat(),forecast_manifest_sha256=hashlib.sha256((card/'manifest.json').read_bytes()).hexdigest(),
        covered=int(rows.market_covered.sum()),total=len(rows),
        files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.glob('*.csv')},
        purpose='Separate descriptive no-vig market reference; no change to model-study primary or paper-return strategy.',
        selection='Fixed DraftKings; use supplied original snapshot, not best price or latest favorable quote.',
        timestamp_note='Local hashes preserve evidence but are not independent timestamp authentication.')
    raw=json.dumps(metadata,sort_keys=True,indent=2).encode();(dest/'benchmark.json').write_bytes(raw)
    (dest/'benchmark.sha256').write_text(hashlib.sha256(raw).hexdigest()+'\n');return dest


def verify_benchmark(card):
    card=Path(card);pred,manifest=verify_card(card);dest=card/'market_benchmark';meta=checked_json(dest/'benchmark.json')
    if meta['bookmaker']!=BOOKMAKER or meta['forecast_manifest_sha256']!=hashlib.sha256((card/'manifest.json').read_bytes()).hexdigest():raise ValueError('Benchmark source mismatch')
    if set(meta['files'])!={'source_quotes.csv','market_probabilities.csv'}:raise ValueError('Incomplete benchmark evidence')
    for name,digest in meta['files'].items():
        if hashlib.sha256((dest/name).read_bytes()).hexdigest()!=digest:raise ValueError('Market evidence integrity failure')
    if not utc_time(manifest['locked_at'])<=utc_time(meta['registered_at'])<pd.to_datetime(pred.ufc_event_date,utc=True).min():raise ValueError('Retrospective benchmark or registration precedes forecasts')
    rows=benchmark_rows(pred,pd.read_csv(dest/'source_quotes.csv'),meta['registered_at'])
    if (rows.loc[rows.market_covered,'odds_collected_at'].map(utc_time)>utc_time(manifest['locked_at'])).any():raise ValueError('Quote collected after paired forecast lock')
    pd.testing.assert_frame_equal(rows,pd.read_csv(dest/'market_probabilities.csv'),check_dtype=False,atol=1e-12,rtol=1e-12)
    if meta['covered']!=int(rows.market_covered.sum()) or meta['total']!=len(rows):raise ValueError('Benchmark coverage mismatch')
    return rows,meta


def benchmark_report(card):
    card=Path(card);market,meta=verify_benchmark(card)
    scores=sorted((card/'scores').glob('*/summary.json'))
    report=dict(bookmaker=BOOKMAKER,covered=meta['covered'],total=meta['total'],paired_decisive=0,
                metrics=None,pending=meta['total'],demonstrated_positive_return=False,
                notes=['Descriptive comparison on identical covered decisive outcomes only.',
                       'Prices are saved reference quotes, not verified executable prices; no profitability claim.'])
    if not scores:return report
    paired,summary=load_score(card,scores[-1].parent)
    report['pending']=summary['pending']
    joined=paired.merge(market[['provider_event_id','market_p_home','market_covered']],on='provider_event_id',validate='one_to_one')
    decisive=joined[joined.status.eq('decisive') & joined.market_covered]
    report['paired_decisive']=len(decisive)
    if len(decisive):
        metrics={}
        for name,col in [('market','market_p_home'),('baseline','baseline_p_home'),('shrink3','shrink3_p_home')]:
            p=decisive[col].clip(1e-15,1-1e-15);y=decisive.target
            metrics[name]=dict(accuracy=float((p>=.5).eq(y).mean()),log_loss=float(-(y*np.log(p)+(1-y)*np.log(1-p)).mean()),brier=float(((p-y)**2).mean()))
        report['metrics']=metrics
    return report
