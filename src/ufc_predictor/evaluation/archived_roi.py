"""Conditional returns using archived prices with unverified quote timing."""
import re,unicodedata
import numpy as np
import pandas as pd
from ufc_predictor.evaluation.selective import eligible_history


def normalize_name(value):
    return re.sub('[^a-z0-9]','',unicodedata.normalize('NFKD',str(value)).encode('ascii','ignore').decode().lower())


def match_archive(archive,fights,names):
    """Exact normalized names and dates only. Winner labels never drive matching."""
    archive=archive.copy()
    archive['date_key']=pd.to_datetime(archive.date.str.replace(r'(\d+)(st|nd|rd|th)',r'\1',regex=True),format='%d %b %y').dt.strftime('%Y-%m-%d')
    index={}
    for row in fights.to_dict('records'):
        a=normalize_name(names[row['fighter_a_id']]);b=normalize_name(names[row['fighter_b_id']])
        index.setdefault((str(row['event_date'])[:10],*sorted([a,b])),[]).append(row)
    matched=[];unmatched=[]
    for source_row,row in enumerate(archive.to_dict('records')):
        first=normalize_name(row['fighter1']);second=normalize_name(row['fighter2'])
        options=index.get((row['date_key'],*sorted([first,second])),[])
        if len(options)!=1:
            unmatched.append(dict(source_row=source_row,reason='unmatched_or_ambiguous_names_date'));continue
        f=options[0];prices=np.asarray([row['fighter1_odds'],row['fighter2_odds']],dtype=float)
        if not np.isfinite(prices).all() or not (prices>1).all():
            unmatched.append(dict(source_row=source_row,reason='invalid_prices'));continue
        a,b=prices if normalize_name(names[f['fighter_a_id']])==first else prices[::-1]
        # Independently flag inconsistent archived outcome labels, not used as features.
        actual=normalize_name(names[f['fighter_a_id']] if f['winner']=='A' else names[f['fighter_b_id']] if f['winner']=='B' else f['winner'])
        observed=normalize_name(row['result'])
        agrees=observed==actual if f['winner'] in ['A','B'] else None
        matched.append(dict(fight_id=f['fight_id'],odds_a=float(a),odds_b=float(b),source_row=source_row,
                            source_url=row['link'],source_scraped_at=row['timestamp'],archive_outcome_agrees=agrees))
    result=pd.DataFrame(matched)
    if not result.empty and result.fight_id.duplicated().any():raise ValueError('Multiple archived quotes match a fight; review before selecting')
    return result,pd.DataFrame(unmatched)


def select_bets(predictions,prices,minimum_probability=.7,minimum_ev=0):
    if predictions.fight_id.duplicated().any() or prices.fight_id.duplicated().any():raise ValueError('Duplicate fight IDs')
    if not .5<=minimum_probability<=1:raise ValueError('Invalid probability threshold')
    if not predictions.target.isin([0,1]).all() or not np.isfinite(predictions.probability).all() or not predictions.probability.between(0,1).all():raise ValueError('Invalid binary predictions')
    pred=predictions.copy();pred['favored_probability']=np.maximum(pred.probability,1-pred.probability)
    pred['qualified_confidence']=eligible_history(pred)&pred.favored_probability.ge(minimum_probability)
    joined=pred.merge(prices,on='fight_id',how='left',validate='one_to_one')
    valid=np.isfinite(joined.odds_a)&np.isfinite(joined.odds_b)&joined.odds_a.gt(1)&joined.odds_b.gt(1)
    joined['favored_side']=np.where(joined.probability>=.5,'a','b')
    joined['decimal_odds']=np.where(joined.favored_side.eq('a'),joined.odds_a,joined.odds_b)
    joined['quoted_ev']=joined.favored_probability*joined.decimal_odds-1
    consistent=joined.archive_outcome_agrees.ne(False) if 'archive_outcome_agrees' in joined else pd.Series(True,index=joined.index)
    joined['status']=np.select([~joined.qualified_confidence,~valid,~consistent,~joined.quoted_ev.gt(minimum_ev)],
                              ['outside_confidence_history_rule','missing_valid_price','archive_outcome_mismatch','no_positive_quoted_ev'],default='selected')
    joined['won']=joined.favored_side.eq('a').eq(joined.target.astype(bool))
    return joined


def flat_returns(audit,stake=10,stress=.02):
    if not np.isfinite(stake) or stake<=0 or not 0<=stress<1:raise ValueError('Invalid stake or payout stress')
    bets=audit[audit.status.eq('selected')].copy().sort_values(['event_date','fight_id'])
    bets['stake_dollars']=stake
    bets['net_profit_dollars']=np.where(bets.won,stake*(bets.decimal_odds-1),-stake)
    bets['stressed_profit_dollars']=np.where(bets.won,stake*(bets.decimal_odds-1)*(1-stress),-stake)
    events=bets.groupby(['event_date','event_id'],sort=True).agg(staked=('stake_dollars','sum'),profit=('net_profit_dollars','sum'),stressed_profit=('stressed_profit_dollars','sum'),bets=('fight_id','size')).reset_index()
    staked=float(bets.stake_dollars.sum());profit=float(bets.net_profit_dollars.sum());stressed=float(bets.stressed_profit_dollars.sum())
    curve=np.r_[0,events.profit.cumsum().to_numpy()]
    interval=None
    if len(events)>=2:
        values=events[['staked','profit']].to_numpy()
        sums=values[np.random.default_rng(42).integers(0,len(values),size=(10000,len(values)))].sum(axis=1)
        interval=np.quantile(sums[:,1]/sums[:,0],[.025,.975]).tolist()
    summary=dict(stake_per_bet_dollars=stake,bets=len(bets),wins=int(bets.won.sum()),losses=int((~bets.won).sum()),
        total_staked_dollars=staked,net_profit_dollars=profit,roi=profit/staked if staked else None,
        stressed_net_profit_dollars=stressed,stressed_roi=stressed/staked if staked else None,
        events_with_bets=len(events),event_settled_max_drawdown_dollars=float((np.maximum.accumulate(curve)-curve).max()),
        descriptive_event_bootstrap_roi_95ci=interval,
        demonstrated_positive_return=False,execution_verified=False,
        limitations=['Archived quote timing, single-book availability and execution are unverified.',
                    'Only price-covered fights simulated; missing quotes are not treated as zero returns.',
                    'Already-inspected development data and retrospectively chosen confidence rule; bootstrap is descriptive, not a fresh significance test.',
                    'Binary decisive fights only; draws/NC excluded from source probability evaluation. No parlay, fees or taxes.'])
    return bets,events,summary


def fractional_kelly_returns(audit,bankroll=1000,fraction=.25,per_bet_cap=.02,event_cap=.05,compound=True):
    """Optional exploratory sizing; all same-event stakes use opening bankroll."""
    if bankroll<=0 or not 0<fraction<=1 or not 0<per_bet_cap<=event_cap<=1:raise ValueError('Invalid bankroll or sizing limits')
    selected=audit[audit.status.eq('selected')].copy().sort_values(['event_date','fight_id'])
    balance=float(bankroll);frames=[]
    # Date clusters also avoid spending winnings between simultaneous cards.
    for date,group in selected.groupby('event_date',sort=True):
        group=group.copy();b=group.decimal_odds-1
        probability=group.selected_probability if 'selected_probability' in group else group.favored_probability
        weights=(fraction*(probability*group.decimal_odds-1)/b).clip(lower=0,upper=per_bet_cap)
        if weights.sum()>event_cap:weights*=event_cap/weights.sum()
        group['opening_bankroll']=balance
        sizing_bankroll=balance if compound else float(bankroll)
        proposed=sizing_bankroll*weights
        if proposed.sum()>balance:proposed*=balance/proposed.sum()
        group['sizing_bankroll']=sizing_bankroll;group['stake_dollars']=proposed
        group['net_profit_dollars']=np.where(group.won,group.stake_dollars*b,-group.stake_dollars)
        balance+=float(group.net_profit_dollars.sum());group['closing_bankroll']=balance;frames.append(group)
    bets=pd.concat(frames,ignore_index=True) if frames else selected.assign(stake_dollars=pd.Series(dtype=float),net_profit_dollars=pd.Series(dtype=float))
    stake=float(bets.stake_dollars.sum());profit=float(bets.net_profit_dollars.sum())
    return bets,dict(initial_bankroll_dollars=bankroll,ending_bankroll_dollars=balance,total_staked_dollars=stake,net_profit_dollars=profit,roi=profit/stake if stake else None,
        fraction=fraction,per_bet_cap=per_bet_cap,event_date_cap=event_cap,compound=compound,
        bankroll_return=profit/bankroll,
        status='exploratory only; parameters not tuned to produce profit',demonstrated_positive_return=False)


def select_all_edge_bets(predictions,prices,minimum_ev=0):
    """Two prior bouts, no confidence cutoff; highest positive-EV side per fight."""
    audit=select_bets(predictions,prices,minimum_probability=.5,minimum_ev=minimum_ev)
    ev_a=audit.probability*audit.odds_a-1
    ev_b=(1-audit.probability)*audit.odds_b-1
    side_a=ev_a.ge(ev_b)
    audit['favored_side']=np.where(side_a,'a','b')  # Legacy ledger side column.
    audit['selected_probability']=np.where(side_a,audit.probability,1-audit.probability)
    audit['decimal_odds']=np.where(side_a,audit.odds_a,audit.odds_b)
    audit['quoted_ev']=np.where(side_a,ev_a,ev_b)
    review=audit.status.isin(['selected','no_positive_quoted_ev'])
    audit.loc[review,'status']=np.where(audit.loc[review,'quoted_ev'].gt(minimum_ev),'selected','no_positive_quoted_ev')
    audit['won']=audit.favored_side.eq('a').eq(audit.target.astype(bool))
    return audit
