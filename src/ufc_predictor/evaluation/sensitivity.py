"""Fixed-scenario stress tests; probability haircuts are assumptions, not bounds."""
import numpy as np
from .archived_roi import select_bets


def conservative_selection(predictions,prices,probability_haircut=0,payout_haircut=0,minimum_ev=.05):
    if not 0<=probability_haircut<=.5 or not 0<=payout_haircut<1:raise ValueError('Invalid stress assumption')
    audit=select_bets(predictions,prices,minimum_probability=.5,minimum_ev=minimum_ev)
    audit['original_decimal_odds']=audit.decimal_odds
    audit['original_quoted_ev']=audit.quoted_ev
    audit['selected_probability']=(audit.favored_probability-probability_haircut).clip(lower=0)
    audit['decimal_odds']=1+(audit.original_decimal_odds-1)*(1-payout_haircut)
    audit['quoted_ev']=audit.selected_probability*audit.decimal_odds-1
    eligible=audit.status.isin(['selected','no_positive_quoted_ev'])
    audit.loc[eligible,'status']=np.where(audit.loc[eligible,'quoted_ev'].ge(minimum_ev),'selected','no_positive_quoted_ev')
    audit['probability_haircut']=probability_haircut;audit['payout_haircut']=payout_haircut
    return audit
