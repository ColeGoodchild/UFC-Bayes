"""Pure market-vs-model comparison; no execution or bet placement."""
from __future__ import annotations
import math

def _fair(a,b):
    if a<=1 or b<=1: raise ValueError('decimal odds must exceed 1')
    x,y=1/a,1/b; s=x+y; return x/s,y/s

def evaluate_market(p_a: float, lower_a: float, odds_a: float, odds_b: float, *, upper_a: float|None=None, max_quote_age_seconds: float|None=None, quote_age_seconds: float|None=None) -> dict:
    vals=(p_a,lower_a,odds_a,odds_b)
    if not all(math.isfinite(float(x)) for x in vals): raise ValueError('all inputs must be finite')
    upper_a = p_a if upper_a is None else float(upper_a)
    if not 0<=lower_a<=p_a<=upper_a<=1: raise ValueError('require 0 <= lower_a <= p_a <= upper_a <= 1')
    if max_quote_age_seconds is not None:
        if quote_age_seconds is None or quote_age_seconds<0 or quote_age_seconds>max_quote_age_seconds: raise ValueError('quote is missing, future-dated, or stale')
    fair_a,fair_b=_fair(float(odds_a),float(odds_b))
    point_a=p_a*odds_a-1; lower_ev_a=lower_a*odds_a-1
    lower_b=(1-upper_a)*odds_b-1; point_b=(1-p_a)*odds_b-1
    return {'market_fair_a':fair_a,'market_fair_b':fair_b,'edge_a_pp':(p_a-fair_a)*100,'edge_b_pp':((1-p_a)-fair_b)*100,'ev_a':point_a,'ev_a_lower':lower_ev_a,'ev_b':point_b,'ev_b_lower':lower_b,'candidate_a':lower_ev_a>0,'candidate_b':lower_b>0,'research_only':True}
