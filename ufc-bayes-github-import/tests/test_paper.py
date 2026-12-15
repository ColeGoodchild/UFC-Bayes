import json,shutil
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd
import pytest
from ufc_predictor.evaluation.paper import create_paper_lock,verify_paper_lock,settle,select,RULES,cohort_report

ROOT=Path(__file__).parents[1]
BEFORE=datetime(2026,10,8,20,tzinfo=timezone.utc)
AFTER=datetime(2026,10,12,tzinfo=timezone.utc)


@pytest.fixture
def paper(tmp_path):
    shutil.copytree(ROOT/'reports'/'prospective',tmp_path/'prospective')
    path=create_paper_lock(tmp_path,BEFORE)
    return tmp_path,path


def test_earliest_snapshot_and_idempotency_even_after_event(paper):
    root,path=paper;bets,policy,pred=verify_paper_lock(path)
    assert policy['prediction_lock_id']=='0bd2580642a4d304cdc5d6f91248689a1904cacf659b6684218aa5734c84e7ab'
    assert len(bets)==8 and len(pred)==12
    assert bets.bookmaker.eq('draftkings').all()
    assert create_paper_lock(root,BEFORE)==path
    assert create_paper_lock(root,AFTER)==path
    assert cohort_report(root/'paper_evaluation')['pending']==8


def test_profit_stress_void_pending_and_no_profitability_claim(paper):
    root,path=paper;bets,policy,pred=verify_paper_lock(path)
    results=pd.DataFrame([dict(provider_event_id=bets.provider_event_id.iloc[0],result=bets.side.iloc[0],result_observed_at=AFTER.isoformat(),result_source_url='https://ufcstats.com/fight-details/test'),dict(provider_event_id=bets.provider_event_id.iloc[1],result='no_contest',result_observed_at=AFTER.isoformat(),result_source_url='https://ufcstats.com/fight-details/test2')])
    rows,summary=settle(path,results,AFTER)
    assert summary['settled']==1 and summary['void']==1 and summary['pending']==6
    assert summary['net_units']==pytest.approx(bets.decimal_odds.iloc[0]-1)
    assert summary['stressed_net_units']==pytest.approx(summary['net_units']*.98)
    assert summary['settled_stake_units']==1
    assert summary['demonstrated_positive_return'] is False and summary['execution_verified'] is False
    # The scorer uses embedded source evidence even if the original reports disappear.
    shutil.rmtree(root/'prospective')
    assert settle(path,results,AFTER)[1]['net_units']==summary['net_units']


def test_preevent_and_unknown_outcome_refused(paper):
    _,path=paper
    empty=pd.DataFrame(columns=['provider_event_id','result','result_observed_at','result_source_url'])
    with pytest.raises(ValueError,match='has not ended'):settle(path,empty,BEFORE)
    unknown=pd.DataFrame([dict(provider_event_id='unknown',result='home',result_observed_at=AFTER.isoformat(),result_source_url='https://ufcstats.com/fight-details/test')])
    with pytest.raises(ValueError,match='Unknown'):settle(path,unknown,AFTER)


def test_quote_after_decision_and_tampered_lock_refused(paper):
    _,path=paper;_,policy,pred=verify_paper_lock(path)
    quotes=pd.read_csv(path/'source_quotes.csv');quotes.loc[quotes.bookmaker.eq('draftkings'),'market_updated_at']='2026-10-09T00:00:00Z'
    with pytest.raises(ValueError,match='unavailable'):select(pred,quotes,policy)
    file=path/'paper_selections.csv';file.write_bytes(file.read_bytes()+b'changed')
    with pytest.raises(ValueError,match='integrity'):verify_paper_lock(path)


def test_cohort_recomputes_scores_and_rejects_changed_profit(paper):
    root,path=paper;bets,_,_=verify_paper_lock(path)
    results=pd.DataFrame([dict(provider_event_id=bets.provider_event_id.iloc[0],result=bets.side.iloc[0],result_observed_at=AFTER.isoformat(),result_source_url='https://ufcstats.com/fight-details/test')])
    rows,summary=settle(path,results,AFTER)
    score_path=path/'scores'/'20261012T000000Z';score_path.mkdir(parents=True)
    rows.to_csv(score_path/'settled_selections.csv',index=False)
    file=score_path/'summary.json';file.write_text(json.dumps(summary))
    report=cohort_report(root/'paper_evaluation')
    assert report['events_with_settled_selections']==1
    assert report['pending']==7 and report['paper_roi']>0
    assert report['event_bootstrap_paper_roi_95ci'] is None
    assert report['demonstrated_positive_return'] is False
    summary['net_units']=100;file.write_text(json.dumps(summary))
    with pytest.raises(ValueError,match='does not match'):cohort_report(root/'paper_evaluation')


def test_primary_review_protocol_tamper_is_rejected(paper):
    root,_=paper
    (root/'paper_evaluation'/'primary_review_protocol.json').write_text('{}')
    (root/'paper_evaluation'/'primary_review_protocol.sha256').write_text('wrong')
    with pytest.raises(ValueError,match='protocol changed'):cohort_report(root/'paper_evaluation')


def test_append_only_score_rejects_identity_conflict_drop_and_tamper(paper):
    from ufc_predictor.evaluation.paper import save_score,load_score
    root,path=paper;bets,_,pred=verify_paper_lock(path)
    ids=bets.provider_event_id.iloc[:2]
    results=pred[pred.provider_event_id.isin(ids)][['provider_event_id','fighter_home_id','fighter_away_id']].copy()
    results['result']='home';results['result_observed_at']=AFTER.isoformat();results['result_source_url']='https://ufcstats.com/fight-details/test'
    bad=results.copy();bad.iloc[0,bad.columns.get_loc('fighter_home_id')]='wrong'
    with pytest.raises(ValueError,match='identities'):save_score(path,bad,AFTER)
    dest=save_score(path,results,AFTER);load_score(path,dest)
    later=datetime(2026,10,13,tzinfo=timezone.utc)
    with pytest.raises(ValueError,match='drops'):save_score(path,results.iloc[:1],later)
    bad=results.copy();bad['result']='away'
    with pytest.raises(ValueError,match='Conflicting'):save_score(path,bad,later)
    f=dest/'outcomes.csv';f.write_text(f.read_text().replace('home,','away,'))
    with pytest.raises(ValueError,match='integrity'):load_score(path,dest)


def test_cancellation_official_source_and_naive_time(paper):
    _,path=paper;bets,_,_=verify_paper_lock(path)
    r=pd.DataFrame([dict(provider_event_id=bets.provider_event_id.iloc[0],result='cancelled',result_observed_at=AFTER.isoformat(),result_source_url='https://www.ufc.com/news/card-update')])
    assert settle(path,r,AFTER)[1]['void']==1
    r['result_observed_at']='2026-10-12T00:00:00'
    with pytest.raises(ValueError,match='timezone'):settle(path,r,AFTER)
