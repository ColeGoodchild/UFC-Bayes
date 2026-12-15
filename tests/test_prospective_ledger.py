import pytest
from ufc_predictor.markets.prospective import ProspectiveLedger

BASE={'event_id':'event-1','fight_id':'fight-1','fighter_a':'A','fighter_b':'B','selection':'A',
      'p_model':0.62,'p_lower':0.58,'entry_book':'fixture','entry_decimal':1.9,
      'market_p_a':1/1.9,'market_p_b':1/2.0,'created_at':'2026-12-14T10:00:00Z',
      'event_start':'2026-12-14T12:00:00Z','model_version':'test','model_sha256':'abc'}

def test_signal_clv_outcome_report_and_append_only(tmp_path):
    ledger=ProspectiveLedger(tmp_path/'paper.sqlite')
    sid=ledger.add_signal(BASE)
    ledger.add_closing_quote(sid,'2026-12-14T11:30:00Z','fixture',1.7,2.2)
    ledger.settle_outcome('fight-1','A','2026-12-14T13:00:00Z')
    report=ledger.report()
    assert report['signals']==1 and report['closing_quotes']==1
    assert report['settled_signals']==1 and report['win_rate']==1.0
    with ledger.connect() as db:
        with pytest.raises(Exception): db.execute('DELETE FROM signals')

def test_closing_quote_must_be_after_signal_before_event(tmp_path):
    ledger=ProspectiveLedger(tmp_path/'paper.sqlite')
    sid=ledger.add_signal(BASE)
    with pytest.raises(ValueError): ledger.add_closing_quote(sid,'2026-12-14T09:59:00Z','fixture',1.8,2.1)
    with pytest.raises(ValueError): ledger.add_closing_quote(sid,'2026-12-14T12:00:00Z','fixture',1.8,2.1)

def test_outcome_cannot_predate_event(tmp_path):
    ledger=ProspectiveLedger(tmp_path/'paper.sqlite')
    ledger.add_signal(BASE)
    with pytest.raises(ValueError): ledger.settle_outcome('fight-1','A','2026-12-14T11:59:59Z')

def test_signal_cannot_be_created_after_event_start(tmp_path):
    ledger=ProspectiveLedger(tmp_path/'paper.sqlite')
    row={**BASE,'created_at':'2026-12-14T12:00:00Z'}
    with pytest.raises(ValueError): ledger.add_signal(row)

def test_report_uses_latest_closing_quote_without_duplicate_settlement(tmp_path):
    ledger=ProspectiveLedger(tmp_path/'paper.sqlite')
    sid=ledger.add_signal(BASE)
    ledger.add_closing_quote(sid,'2026-12-14T11:00:00Z','book1',1.8,2.1)
    ledger.add_closing_quote(sid,'2026-12-14T11:30:00Z','book2',1.7,2.2)
    ledger.settle_outcome('fight-1','A','2026-12-14T13:00:00Z')
    report=ledger.report()
    assert report['signals']==1
    assert report['closing_quotes']==1
    assert report['settled_signals']==1
    assert report['flat_one_unit_net_profit']==pytest.approx(.9)
    assert report['flat_one_unit_roi_pct']==pytest.approx(90.0)
    assert report['brier_score']==pytest.approx((.62-1)**2)
