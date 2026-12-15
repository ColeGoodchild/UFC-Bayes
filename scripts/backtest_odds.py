"""Exploratory flat-stake simulation on supplied historical odds, never live bets."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from ufc_predictor.config import REPORT_DIR

REQUIRED=['fight_id','bookmaker','odds_timestamp','decision_timestamp','decimal_odds_a','decimal_odds_b']


def validate_and_join(odds,predictions):
    missing=set(REQUIRED)-set(odds)
    if missing:raise ValueError(f'Missing odds fields: {sorted(missing)}')
    if odds.empty:raise ValueError('No historical odds supplied; template rows are not a backtest.')
    odds=odds.copy();predictions=predictions.copy()
    for c in REQUIRED:
        if odds[c].isna().any():raise ValueError(f'Missing {c}')
    for c in ['odds_timestamp','decision_timestamp']:
        odds[c]=pd.to_datetime(odds[c],utc=True,errors='raise')
    for c in ['decimal_odds_a','decimal_odds_b']:
        odds[c]=pd.to_numeric(odds[c],errors='raise')
        if not np.isfinite(odds[c]).all() or (odds[c]<=1).any():raise ValueError('Decimal odds must be finite and greater than 1')
    if (odds.odds_timestamp>odds.decision_timestamp).any():raise ValueError('Odds observed after decision time')
    if odds.duplicated(['fight_id','bookmaker','odds_timestamp','decision_timestamp']).any():raise ValueError('Duplicate odds snapshots')
    if predictions.fight_id.duplicated().any():raise ValueError('Duplicate prediction IDs')
    joined=odds.merge(predictions,on='fight_id',how='left',validate='many_to_one',indicator=True)
    if (joined._merge!='both').any():raise ValueError('Unknown fight IDs: '+str(joined.loc[joined._merge!='both','fight_id'].tolist()[:10]))
    event_boundary=pd.to_datetime(joined.event_date,utc=True).dt.normalize()
    # Only event dates are known: a conservative cutoff excludes same-day odds.
    if (joined.decision_timestamp>=event_boundary).any():raise ValueError('Decision must be before event-date 00:00 UTC; exact fight start timestamps are unavailable')
    if joined.groupby('fight_id').decision_timestamp.nunique().gt(1).any():raise ValueError('Use one fixed decision time per fight')
    # Latest snapshot available at decision time, separately for each bookmaker.
    joined=joined.sort_values('odds_timestamp').drop_duplicates(['fight_id','bookmaker'],keep='last').copy()
    joined['vig']=1/joined.decimal_odds_a+1/joined.decimal_odds_b-1
    joined['market_p_a']=(1/joined.decimal_odds_a)/(1/joined.decimal_odds_a+1/joined.decimal_odds_b)
    joined['edge_a']=joined.p_a-joined.market_p_a
    joined['ev_a']=joined.p_a*joined.decimal_odds_a-1
    joined['ev_b']=(1-joined.p_a)*joined.decimal_odds_b-1
    return joined


def simulate(joined,min_ev=.05):
    # Select the best available quoted side/book once per fight, using probabilities only.
    rows=[]
    for row in joined.to_dict('records'):
        for side in ('a','b'):
            rows.append(dict(fight_id=row['fight_id'],event_id=row['event_id'],decision_timestamp=row['decision_timestamp'],bookmaker=row['bookmaker'],side=side,ev=row['ev_'+side],odds=row['decimal_odds_'+side],target=row['target']))
    bets=pd.DataFrame(rows).sort_values(['fight_id','ev','bookmaker','side'],ascending=[True,False,True,True]).drop_duplicates('fight_id')
    bets=bets[bets.ev>=min_ev].sort_values(['decision_timestamp','fight_id']).copy()
    bets['won']=((bets.side=='a')&(bets.target==1))|((bets.side=='b')&(bets.target==0))
    bets['profit']=np.where(bets.won,bets.odds-1,-1)
    events=bets.groupby('event_id',sort=False).profit.sum()
    curve=np.r_[0,events.cumsum().to_numpy()];drawdown=np.maximum.accumulate(curve)-curve
    summary=dict(eligible_fights=int(joined.fight_id.nunique()),bets=len(bets),units_staked=len(bets),net_units=float(bets.profit.sum()),roi=float(bets.profit.mean()) if len(bets) else None,event_settled_max_drawdown_units=float(drawdown.max()),min_expected_return=min_ev,notes=['Exploratory simulation on already evaluated holdout, not a fresh profitability test.','One unit per bet, at most one bet per fight; no compounding or live betting.','Quoted odds assumed executable; availability, limits, fees and rejected bets not modeled.','Exact fight timestamps unavailable: decisions required before event-date midnight UTC.','No target-driven threshold tuning; default EV threshold 5%.'])
    return bets,summary


def main():
    p=argparse.ArgumentParser();p.add_argument('odds_csv',type=Path);args=p.parse_args()
    odds=pd.read_csv(args.odds_csv,dtype={'fight_id':str})
    pred=pd.read_parquet(REPORT_DIR/'final_holdout_predictions.parquet')
    joined=validate_and_join(odds,pred);bets,summary=simulate(joined)
    joined.to_csv(REPORT_DIR/'market_comparison.csv',index=False)
    bets.to_csv(REPORT_DIR/'simulated_bets.csv',index=False)
    (REPORT_DIR/'odds_backtest.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
