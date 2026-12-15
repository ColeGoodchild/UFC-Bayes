import json
import pandas as pd
import pytest
from test_shadow import study,card,outcomes,NOW
from ufc_predictor.evaluation.market import register_benchmark,benchmark_report,verify_benchmark
from ufc_predictor.evaluation.shadow import save_score

LOCK_TIME='2026-01-20T01:00:00Z'


def quotes(dest):
    pred=pd.read_csv(dest/'paired_forecasts.csv')
    return pred[['provider_event_id','fighter_home_id','fighter_away_id']].assign(
        bookmaker='draftkings',odds_collected_at='2026-01-19T12:00:00Z',market_updated_at='2026-01-19T11:59:00Z',
        decimal_odds_home=1.5,decimal_odds_away=3.)


def test_no_vig_and_pending_state(study):
    dest=card(study);register_benchmark(dest,quotes(dest),LOCK_TIME)
    rows,meta=verify_benchmark(dest)
    assert rows.market_p_home.eq(2/3).all()
    assert rows.overround.eq(0).all()
    assert benchmark_report(dest)['metrics'] is None
    with pytest.raises(ValueError,match='already locked'):register_benchmark(dest,quotes(dest),LOCK_TIME)


def test_all_models_use_identical_covered_decisive_results(study):
    dest=card(study);register_benchmark(dest,quotes(dest).iloc[:2],LOCK_TIME)
    save_score(dest,outcomes(dest,['home','away','draw','home']),NOW)
    report=benchmark_report(dest)
    assert report['covered']==2 and report['paired_decisive']==2
    for metrics in report['metrics'].values():assert metrics['accuracy']==.5
    assert report['demonstrated_positive_return'] is False


@pytest.mark.parametrize('invalid',['identity','price','stale','after_forecast','duplicate','unknown','timezone'])
def test_invalid_quotes_rejected(study,invalid):
    dest=card(study);q=quotes(dest)
    if invalid=='identity':q.loc[0,'fighter_home_id']='wrong'
    if invalid=='price':q.loc[0,'decimal_odds_home']=1
    if invalid=='stale':q.loc[0,'market_updated_at']='2026-01-17T00:00:00Z'
    if invalid=='after_forecast':q.loc[0,'odds_collected_at']='2026-01-20T00:30:00Z'
    if invalid=='duplicate':q=pd.concat([q,q.iloc[:1]])
    if invalid=='unknown':q.loc[0,'provider_event_id']='unknown'
    if invalid=='timezone':q.loc[0,'odds_collected_at']='2026-01-19T12:00:00'
    with pytest.raises(ValueError):register_benchmark(dest,q,LOCK_TIME)
    assert not (dest/'market_benchmark').exists()


def test_market_tamper_detected(study):
    dest=card(study);folder=register_benchmark(dest,quotes(dest),LOCK_TIME)
    file=folder/'source_quotes.csv';file.write_bytes(file.read_bytes()+b'changed')
    with pytest.raises(ValueError,match='integrity'):verify_benchmark(dest)
