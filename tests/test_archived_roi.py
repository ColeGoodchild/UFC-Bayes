import numpy as np
import pandas as pd
import pytest
from ufc_predictor.evaluation.archived_roi import select_bets,flat_returns,fractional_kelly_returns,match_archive


def predictions():
    return pd.DataFrame(dict(fight_id=['one','two','three','four'],event_id=['e1','e1','e2','e3'],event_date=['2020-01-01','2020-01-01','2020-02-01','2020-03-01'],
        probability=[.8,.2,.75,.9],target=[1,1,1,1],a_pre_observed_fights=[2,3,2,1],b_pre_observed_fights=[2,3,2,5]))


def prices():
    return pd.DataFrame(dict(fight_id=['one','two','three','four'],odds_a=[1.5,3.,1.2,2.],odds_b=[3.,1.5,3.,2.]))


def test_ten_dollar_payoffs_and_ev_filter():
    audit=select_bets(predictions(),prices())
    assert audit.status.tolist()==['selected','selected','no_positive_quoted_ev','outside_confidence_history_rule']
    bets,events,s=flat_returns(audit)
    assert bets.net_profit_dollars.tolist()==[5,-10]
    assert s['total_staked_dollars']==20 and s['net_profit_dollars']==-5
    assert s['roi']==-.25 and s['stressed_net_profit_dollars']==pytest.approx(-5.1)
    assert s['demonstrated_positive_return'] is False


def test_missing_price_not_a_zero_return_bet():
    audit=select_bets(predictions(),prices().iloc[:1])
    assert audit.status.tolist()==['selected','missing_valid_price','missing_valid_price','outside_confidence_history_rule']
    _,_,s=flat_returns(audit)
    assert s['bets']==1 and s['total_staked_dollars']==10


def test_away_favorite_result_and_no_outcome_selection():
    p=predictions();first=select_bets(p,prices())
    p.target=1-p.target;second=select_bets(p,prices())
    assert first.status.equals(second.status)
    assert first.favored_side.iloc[1]=='b' and not first.won.iloc[1]
    assert second.won.iloc[1]


def test_kelly_does_not_spend_same_event_winnings_and_caps_exposure():
    audit=select_bets(predictions(),prices())
    bets,s=fractional_kelly_returns(audit,bankroll=1000,fraction=.25,per_bet_cap=.02,event_cap=.03)
    assert bets.opening_bankroll.tolist()==[1000,1000]
    assert bets.stake_dollars.tolist()==pytest.approx([15,15])
    assert s['ending_bankroll_dollars']==pytest.approx(992.5)
    assert s['roi']==pytest.approx(-.25)
    assert s['demonstrated_positive_return'] is False


def test_zero_edge_is_not_selected():
    p=predictions().iloc[:1];q=prices().iloc[:1].copy();q.odds_a=1.25
    audit=select_bets(p,q)
    assert audit.status.iloc[0]=='no_positive_quoted_ev'
    _,_,s=flat_returns(audit)
    assert s['bets']==0 and s['roi'] is None


def test_archive_orientation_mapping_and_outcome_audit():
    f=pd.DataFrame([dict(fight_id='f',event_date='2020-01-01',fighter_a_id='a',fighter_b_id='b',winner='A')])
    names=pd.Series({'a':'José Silva','b':'Joe Doe'})
    archive=pd.DataFrame([dict(date='1st Jan 20',fighter1='Joe Doe',fighter2='Jose Silva',fighter1_odds=3.,fighter2_odds=1.5,
                              result='Jose Silva',timestamp='2021-01-01',link='https://example.test')])
    matched,unmatched=match_archive(archive,f,names)
    assert matched.odds_a.iloc[0]==1.5 and matched.odds_b.iloc[0]==3.
    assert matched.archive_outcome_agrees.iloc[0] and unmatched.empty
    # Scrape time is retained honestly; no pre-event decision timestamp is invented.
    assert matched.source_scraped_at.iloc[0]=='2021-01-01'
    assert 'decision_timestamp' not in matched
    with pytest.raises(ValueError):match_archive(pd.concat([archive,archive]),f,names)


def test_any_side_can_select_underdog_without_outcome_leakage():
    from ufc_predictor.evaluation.archived_roi import select_all_edge_bets
    p=predictions().iloc[:1].copy();p.probability=.6
    q=prices().iloc[:1].copy();q.odds_a=1.5;q.odds_b=3.
    audit=select_all_edge_bets(p,q)
    assert audit.status.iloc[0]=='selected' and audit.favored_side.iloc[0]=='b'
    assert audit.selected_probability.iloc[0]==pytest.approx(.4)
    p.target=1-p.target
    assert select_all_edge_bets(p,q).favored_side.equals(audit.favored_side)
    bets,_=fractional_kelly_returns(audit)
    assert bets.stake_dollars.iloc[0]==pytest.approx(20)


def test_fixed_reference_kelly_does_not_compound_previous_losses():
    audit=select_bets(predictions(),prices())
    extra=audit.iloc[:1].copy();extra.event_date='2020-04-01';extra.fight_id='extra'
    combined=pd.concat([audit,extra],ignore_index=True)
    fixed,_=fractional_kelly_returns(combined,compound=False)
    compounded,_=fractional_kelly_returns(combined,compound=True)
    assert fixed.stake_dollars.iloc[-1]==pytest.approx(20)
    assert compounded.stake_dollars.iloc[-1]==pytest.approx(19.8)
