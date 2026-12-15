import json
from pathlib import Path
import pandas as pd
import pytest
from ufc_predictor.evaluation.current_odds import match_current
ROOT=Path(__file__).parents[1]


def inputs():
    p=pd.read_csv(ROOT/'reports/paper_evaluation/45c527aa3b3330f9d87bf4c7edfe805b0dc4cef3ef6fd89807a016a696e0ee5b/source_predictions.csv')
    s=json.loads((ROOT/'data/odds_api/20261010T160934240273Z.json').read_text())
    a=json.loads((ROOT/'reports/reviewed_card_aliases.json').read_text())['aliases']
    return p,s,a


def test_reversed_listing_keeps_prices_attached_to_fighters():
    q,a=match_current(*inputs(),'2026-10-10T21:00:00Z',now='2026-10-10T16:15:00Z')
    assert q.provider_event_id.nunique()==12 and len(q)==24
    row=q[q.provider_event_id.eq('87552145280ee8da5dc5ce22d35a9a83')&q.bookmaker.eq('fanduel')].iloc[0]
    assert row.provider_order_reversed and row.decimal_odds_home==1.77
    assert a.status.eq('matched').sum()==12


def test_stale_or_poststart_snapshot_refused():
    with pytest.raises(ValueError,match='older'):match_current(*inputs(),'2026-10-10T21:00:00Z',now='2026-10-10T18:00:00Z')
    with pytest.raises(ValueError,match='precede'):match_current(*inputs(),'2026-10-10T21:00:00Z',now='2026-10-10T21:00:00Z')


def test_missing_opponent_outcome_does_not_make_a_pair():
    p,s,a=inputs()
    for e in s['events']:
        for b in e['bookmakers']:
            for m in b['markets']:m['outcomes']=m['outcomes'][:1]
    quotes,audit=match_current(p,s,a,'2026-10-10T21:00:00Z',now='2026-10-10T16:15:00Z')
    assert quotes.empty and audit.status.eq('rejected_quote').any()
