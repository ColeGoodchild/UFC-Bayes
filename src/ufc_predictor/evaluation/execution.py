"""Receipt-based cash returns, kept separate from simulated quote returns."""
import numpy as np
import pandas as pd


def cash_returns(receipts):
    required=['bet_id','provider_event_id','accepted_at','settled_at','stake_dollars','returned_dollars','fees_dollars','status','receipt_reference']
    if not set(required).issubset(receipts):raise ValueError('Missing receipt fields')
    r=receipts.copy()
    if r[required].isna().any().any() or r.bet_id.duplicated().any():raise ValueError('Incomplete or duplicate receipts')
    if any(not str(x).strip() for x in r.receipt_reference):raise ValueError('Receipt evidence required')
    if not r.status.isin(['win','loss','void']).all():raise ValueError('Only settled receipts; pending exposure must be reported separately')
    for c in ['stake_dollars','returned_dollars','fees_dollars']:
        if not np.isfinite(r[c]).all() or (r[c]<0).any():raise ValueError('Invalid cash amounts')
    if (r.stake_dollars<=0).any():raise ValueError('Stake must be positive')
    for c in ['accepted_at','settled_at']:
        if any(pd.Timestamp(x).tzinfo is None for x in r[c]):raise ValueError('Receipt timestamps require timezone')
        r[c]=pd.to_datetime(r[c],utc=True)
    if (r.settled_at<r.accepted_at).any():raise ValueError('Settlement precedes acceptance')
    # returned_dollars is gross cash credited including any returned principal.
    if not np.allclose(r.loc[r.status.eq('void'),'returned_dollars'],r.loc[r.status.eq('void'),'stake_dollars']):raise ValueError('Void must return principal; represent charges in fees')
    if r.loc[r.status.eq('loss'),'returned_dollars'].ne(0).any():raise ValueError('Loss must have zero gross return')
    if (r.loc[r.status.eq('win'),'returned_dollars']<=r.loc[r.status.eq('win'),'stake_dollars']).any():raise ValueError('Win must return more than principal')
    r['net_profit_dollars']=r.returned_dollars-r.stake_dollars-r.fees_dollars
    profit=float(r.net_profit_dollars.sum());turnover=float(r.loc[~r.status.eq('void'),'stake_dollars'].sum())
    return r,dict(settled_receipts=len(r),void=int(r.status.eq('void').sum()),settled_nonvoid_stakes_dollars=turnover,net_profit_dollars=profit,
        roi=profit/turnover if turnover else None,fees_dollars=float(r.fees_dollars.sum()),
        independent_receipt_authentication=False,demonstrated_positive_return=False,
        scope='Cash arithmetic from supplied receipts; not a model-policy attribution or independent execution audit.')
