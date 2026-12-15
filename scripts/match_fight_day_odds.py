"""Match a fresh upload and append an exploratory paper comparison."""
import argparse,hashlib,json,math
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd
from ufc_predictor.config import REPORT_DIR
from ufc_predictor.evaluation.paper import verify_paper_lock
from ufc_predictor.evaluation.fight_day import read_context_lock
from ufc_predictor.evaluation.current_odds import match_current


def main():
    a=argparse.ArgumentParser();a.add_argument('--snapshot',required=True,type=Path)
    a.add_argument('--paper-lock',type=Path,default=REPORT_DIR/'paper_evaluation/45c527aa3b3330f9d87bf4c7edfe805b0dc4cef3ef6fd89807a016a696e0ee5b')
    a.add_argument('--context-lock',type=Path);a.add_argument('--aliases',type=Path,default=REPORT_DIR/'reviewed_card_aliases.json');args=a.parse_args()
    now=datetime.now(timezone.utc);bets,policy,pred=verify_paper_lock(args.paper_lock)
    context_dir=args.context_lock or sorted((REPORT_DIR/'fight_day').glob('*/forecast.json'))[-1].parent
    context=read_context_lock(context_dir)
    if context['source_paper_lock']!=args.paper_lock.name:raise ValueError('Context and paper lock differ')
    snapshot_raw=args.snapshot.read_bytes();snapshot=json.loads(snapshot_raw)
    aliases=json.loads(args.aliases.read_text())['aliases']
    quotes,audit=match_current(pred,snapshot,aliases,context['event_start'],now)
    if quotes.empty:raise ValueError('No valid DraftKings/FanDuel quotes; inspect snapshot and mappings')
    rows=[];flags={r['provider_event_id']:r for r in context['fights']}
    for p in pred.to_dict('records'):
        side='home' if p['p_home']>=.5 else 'away';prob=p['p_'+side];q=quotes[quotes.provider_event_id.eq(p['provider_event_id'])].copy();reasons=[]
        if p['home_observed_fights']<2 or p['away_observed_fights']<2:reasons.append('insufficient_history')
        facts=flags[p['provider_event_id']]['context']
        if facts:reasons.append('context_review_hold')
        row=dict(provider_event_id=p['provider_event_id'],fighter_home=p['fighter_home'],fighter_away=p['fighter_away'],favored_fighter=p['fighter_'+side],favored_side=side,probability=prob,context=facts,books=q.to_dict('records'))
        if q.empty:reasons.append('no_valid_quote');row.update(bookmaker=None,decimal_odds=None,raw_ev=None,stressed_ev=None,kelly_fraction=0)
        else:
            q['selected_odds']=q['decimal_odds_'+side];best=q.sort_values(['selected_odds','bookmaker'],ascending=[False,True]).iloc[0];price=float(best.selected_odds);stress_price=1+(price-1)*.98;stress_p=max(0,prob-.02);ev=stress_p*stress_price-1
            if ev<.05:reasons.append('below_stressed_ev_5pct')
            fraction=max(0,min(.02,.25*ev/(stress_price-1)))
            row.update(bookmaker=best.bookmaker,decimal_odds=price,raw_ev=prob*price-1,stressed_probability=stress_p,stressed_decimal_odds=stress_price,stressed_ev=ev,kelly_fraction=fraction if not reasons else 0)
        row.update(reasons=reasons,action='paper_candidate' if not reasons else 'pass',flat_comparison_dollars=10 if not reasons else 0)
        rows.append(row)
    total=sum(r['kelly_fraction'] for r in rows);scale=min(1,.05/total) if total else 1
    for r in rows:r['illustrative_kelly_dollars']=math.floor(1000*r['kelly_fraction']*scale*100+1e-9)/100
    out=REPORT_DIR/'price_reviews'/now.strftime('%Y%m%dT%H%M%S%fZ');out.mkdir(parents=True)
    quotes.to_csv(out/'matched_quotes.csv',index=False);audit.to_csv(out/'matching_audit.csv',index=False);(out/'source_snapshot.json').write_bytes(snapshot_raw)
    report=dict(created_at=now.isoformat(),source_prediction_lock=policy['prediction_lock_id'],source_paper_lock=args.paper_lock.name,context_locked_at=context['locked_at'],snapshot_collected_at=snapshot['collected_at'],event_date=context['event_date'],matched_fights=int(quotes.provider_event_id.nunique()),paired_bookmaker_quotes=len(quotes),bankroll_dollars=1000,policy_status='Exploratory fight-day comparison, not registered primary test; prior-day cutoff was missed.',assumptions='Original baseline favored side; both fighters >=2 observed bouts; context-flagged fights held; subtract 2pp probability and 2% winning payout; EV>=5%; quarter Kelly capped 2%/fight and 5%/card; no account availability/fee verification.',probabilities_changed=False,original_study_unchanged=True,execution_verified=False,fights=rows,input_hashes={'snapshot':hashlib.sha256(snapshot_raw).hexdigest(),'context':hashlib.sha256((context_dir/'forecast.json').read_bytes()).hexdigest()})
    report['files']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}
    blob=json.dumps(report,indent=2,sort_keys=True).encode();(out/'review.json').write_bytes(blob);(out/'review.sha256').write_text(hashlib.sha256(blob).hexdigest())
    print(pd.DataFrame(rows)[['favored_fighter','probability','bookmaker','decimal_odds','raw_ev','stressed_ev','action','illustrative_kelly_dollars','reasons']].to_string(index=False));print('Matched:',report['matched_fights'],'fights;',len(quotes),'paired quotes. Saved:',out)

if __name__=='__main__':main()
