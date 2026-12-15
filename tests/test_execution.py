import pandas as pd
import pytest
from ufc_predictor.evaluation.execution import cash_returns


def test_cash_roi_includes_fees_and_void_refunds():
    rows=pd.DataFrame([dict(bet_id=str(i),provider_event_id=str(i),accepted_at='2026-10-08T20:00:00Z',settled_at='2026-10-11T20:00:00Z',stake_dollars=10,returned_dollars=returned,fees_dollars=1,status=status,receipt_reference='redacted-receipt') for i,(status,returned) in enumerate([('win',25),('loss',0),('void',10)])])
    _,s=cash_returns(rows)
    assert s['net_profit_dollars']==2 and s['roi']==.1 and s['void']==1
    rows.loc[0,'fees_dollars']=None
    with pytest.raises(ValueError,match='Incomplete'):cash_returns(rows)
