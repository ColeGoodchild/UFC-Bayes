"""Filtered research view of frozen probabilities; never replaces original locks."""
import argparse,json,hashlib
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from ufc_predictor.config import REPORT_DIR
from ufc_predictor.evaluation.paper import verify_paper_lock
from ufc_predictor.evaluation.selective import eligible_history


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--minimum-probability',type=float,default=.5);parser.add_argument('--minimum-quoted-ev',type=float,default=None);args=parser.parse_args()
    if not .5<=args.minimum_probability<=1:parser.error('Probability must be between .5 and 1')
    source=REPORT_DIR/'paper_evaluation'/'45c527aa3b3330f9d87bf4c7edfe805b0dc4cef3ef6fd89807a016a696e0ee5b'
    bets,_,pred=verify_paper_lock(source)
    eligible=eligible_history(pred,home='home_observed_fights',away='away_observed_fights')
    selected=pred.loc[eligible & pred[['p_home','p_away']].max(axis=1).ge(args.minimum_probability)].copy()
    selected['favored_side']=np.where(selected.p_home>=.5,'home','away')
    selected['favored_fighter']=np.where(selected.favored_side.eq('home'),selected.fighter_home,selected.fighter_away)
    selected['favored_probability']=selected[['p_home','p_away']].max(axis=1)
    quotes=pd.read_csv(source/'source_quotes.csv');quotes=quotes[quotes.bookmaker.eq('draftkings')]
    selected=selected.merge(quotes[['provider_event_id','decimal_odds_home','decimal_odds_away','market_updated_at']],on='provider_event_id',how='left',validate='one_to_one')
    selected['favored_saved_odds']=np.where(selected.favored_side.eq('home'),selected.decimal_odds_home,selected.decimal_odds_away)
    selected['favored_quoted_ev']=selected.favored_probability*selected.favored_saved_odds-1
    if args.minimum_quoted_ev is not None:selected=selected[selected.favored_quoted_ev.ge(args.minimum_quoted_ev)].copy()
    selected['original_paper_selected']=selected.provider_event_id.isin(bets.provider_event_id)
    selected=selected.sort_values(['favored_probability','provider_event_id'],ascending=[False,True])
    now=datetime.now(timezone.utc);dest=REPORT_DIR/'eligible_views'/now.strftime('%Y%m%dT%H%M%S%fZ');dest.mkdir(parents=True)
    selected.to_csv(dest/'shortlist.csv',index=False)
    (dest/'summary.json').write_text(json.dumps(dict(created_at=now.isoformat(),total_locked=len(pred),eligible_history=int(eligible.sum()),shown=len(selected),minimum_probability=args.minimum_probability,minimum_quoted_ev=args.minimum_quoted_ev,
        source_lock=source.name,source_sha256=hashlib.sha256((source/'source_predictions.csv').read_bytes()).hexdigest(),
        purpose='Research shortlist: not a new locked betting strategy or proven opportunity ranking.',
        notes=['Original paper selections and shadow primary retain their original coverage.',
               'Confidence-only favored sides can differ from original expected-return selections.',
               'Prices are saved October 8 quotes; current execution and positive return are unverified.']),indent=2))
    print(selected[['favored_fighter','favored_probability','favored_saved_odds','favored_quoted_ev']].to_string(index=False));print('Saved:',dest)

if __name__=='__main__':main()
