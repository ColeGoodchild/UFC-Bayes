#!/usr/bin/env python3
"""Compare a frozen model probability with a two-way market and optionally log a paper signal.

Input JSON fields: event_id, fight_id, fighter_a, fighter_b, created_at, event_start,
model_version, model_sha256, p_a, lower_a, entry_book, odds_a, odds_b.
No network calls and no bet placement.
"""
import argparse,json
from pathlib import Path
from ufc_predictor.markets.mispricing import evaluate_market
from ufc_predictor.markets.prospective import ProspectiveLedger
p=argparse.ArgumentParser(); p.add_argument('--input',required=True); p.add_argument('--db',default='data/prospective/prospective.sqlite3'); p.add_argument('--min-edge-pp',type=float,default=0.0); a=p.parse_args()
r=json.loads(Path(a.input).read_text())
m=evaluate_market(float(r['p_a']),float(r['lower_a']),float(r['odds_a']),float(r['odds_b']),upper_a=float(r['upper_a']))
choices=[]
if m['candidate_a'] and m['edge_a_pp']>=a.min_edge_pp: choices.append(('A',r['p_a'],r['lower_a'],r['odds_a'],1/r['odds_a'],1/r['odds_b']))
if m['candidate_b'] and m['edge_b_pp']>=a.min_edge_pp: choices.append(('B',1-r['p_a'],1-r['upper_a'],r['odds_b'],1/r['odds_a'],1/r['odds_b']))
logged=[]
for selection,p_model,p_lower,price,raw_a,raw_b in choices:
    row={k:r[k] for k in ('event_id','fight_id','fighter_a','fighter_b','created_at','event_start','model_version','model_sha256')}
    row.update({'selection':selection,'p_model':p_model,'p_lower':p_lower,'entry_book':r['entry_book'],'entry_decimal':price,'market_p_a':raw_a,'market_p_b':raw_b})
    logged.append(ProspectiveLedger(a.db).add_signal(row))
print(json.dumps({'market_analysis':m,'signals_logged':logged,'status':'paper_research_only'},indent=2))
