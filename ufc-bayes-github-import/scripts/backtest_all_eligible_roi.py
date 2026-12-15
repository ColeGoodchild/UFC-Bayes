"""All two-prior eligible fights: flat, fixed-reference Kelly and compounded Kelly."""
import hashlib,json
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from ufc_predictor.config import DATA_DIR,PROCESSED_DIR,REPORT_DIR
from ufc_predictor.evaluation.archived_roi import match_archive,select_bets,select_all_edge_bets,flat_returns,fractional_kelly_returns


def main():
    source=REPORT_DIR/'research'/'20261008T215727342667Z'/'chronological_predictions.parquet'
    pred=pd.read_parquet(source);pred=pred[(pred.candidate=='baseline')&(pred.training=='all_history')].copy()
    archive_file=DATA_DIR/'external'/'odds_raw.csv';archive=pd.read_csv(archive_file)
    fights=pd.read_parquet(PROCESSED_DIR/'fights.parquet');names=pd.read_parquet(PROCESSED_DIR/'fighters.parquet').set_index('fighter_id').fighter_name
    prices,unmatched=match_archive(archive,fights,names);audit=select_all_edge_bets(pred,prices)
    now=datetime.now(timezone.utc);run=REPORT_DIR/'all_eligible_roi'/now.strftime('%Y%m%dT%H%M%S%fZ');run.mkdir(parents=True)
    selected=audit[audit.status.eq('selected')]
    protocol=dict(created_at=now.isoformat(),study_type='Retrospective exploratory, unverified archived prices',
        model='Exact baseline/all_history annual predictions; unchanged from confidence experiment',
        filters='Both sides >=2 observed prior UFC bouts; no minimum confidence; highest positive quoted-EV side, one side per fight, A wins EV ties.',
        flat_stake=10,kelly_fraction=.25,initial_bankroll=1000,per_bet_cap=.02,per_date_cap=.05,
        sizing='Quarter Kelly uses selected-side probability and payout. Compare fixed $1000 reference bankroll versus current compounded bankroll. All same-date bets use opening bankroll; caps applied jointly. No strategy tuned to achieve profitability.',
        input_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source,archive_file]},
        provenance='Archive scrape timestamps are not pre-event quote timestamps; no executable-price claim.')
    (run/'protocol.json').write_text(json.dumps(protocol,indent=2));audit.to_csv(run/'coverage_audit.csv',index=False)
    unmatched.to_csv(run/'unmatched_archive_rows.csv',index=False)
    flat,events,flat_summary=flat_returns(audit);flat.to_csv(run/'flat_10_ledger.csv',index=False);events.to_csv(run/'flat_event_returns.csv',index=False)
    strategies={'flat_10':flat_summary};years=[]
    for name,bets in [('flat_10',flat)]:
        d=bets.assign(year=pd.to_datetime(bets.event_date).dt.year).groupby('year').agg(bets=('fight_id','size'),staked=('stake_dollars','sum'),profit=('net_profit_dollars','sum')).reset_index();d['strategy']=name;years.append(d)
    for name,compound in [('fixed_reference_quarter_kelly',False),('compounded_quarter_kelly',True)]:
        bets,summary=fractional_kelly_returns(audit,compound=compound)
        returns=bets.groupby('event_date',sort=True).net_profit_dollars.sum()
        curve=np.r_[1000,1000+returns.cumsum().to_numpy()]
        summary['event_settled_max_drawdown_dollars']=float((np.maximum.accumulate(curve)-curve).max())
        summary['bets']=len(bets);summary['wins']=int(bets.won.sum());summary['losses']=int((~bets.won).sum())
        strategies[name]=summary;bets.to_csv(run/(name+'_ledger.csv'),index=False)
        d=bets.assign(year=pd.to_datetime(bets.event_date).dt.year).groupby('year').agg(bets=('fight_id','size'),staked=('stake_dollars','sum'),profit=('net_profit_dollars','sum')).reset_index();d['strategy']=name;years.append(d)
    yearly=pd.concat(years,ignore_index=True);yearly['roi']=yearly.profit/yearly.staked;yearly.to_csv(run/'year_returns.csv',index=False)
    qualified=audit[audit.qualified_confidence]
    report=dict(total_predictions=len(pred),history_eligible=len(qualified),price_covered=int(qualified.odds_a.notna().sum()),missing_prices=int(qualified.status.eq('missing_valid_price').sum()),
        archive_outcome_mismatches=int(qualified.status.eq('archive_outcome_mismatch').sum()),no_positive_ev=int(qualified.status.eq('no_positive_quoted_ev').sum()),bets=len(selected),
        selected_underdog_probability_count=int(selected.selected_probability.lt(.5).sum()),strategies=strategies,
        complete_all_fights_roi_available=False,demonstrated_positive_return=False,cloud_productization_gate='paused',
        notes=['No 70% confidence cutoff. Same bets and prices for all staking comparisons.',
        'Return on wagers (net/sum stakes) is separate from return on initial bankroll.',
        'Fixed-reference Kelly stakes can exceed current-bankroll percentage caps after losses; total affordability is enforced.',
        'Historical prices and selections are exploratory and not independently timestamp verified. No live orders or fresh validation.'])
    favorite_audit=select_bets(pred,prices,minimum_probability=.5)
    favorite_audit.to_csv(run/'favorite_only_coverage_audit.csv',index=False)
    favorite_strategies={}
    fb,fe,fs=flat_returns(favorite_audit)
    favorite_strategies['flat_10']=fs
    fb.to_csv(run/'favorite_only_flat_10_ledger.csv',index=False)
    for name,compound in [('fixed_reference_quarter_kelly',False),('compounded_quarter_kelly',True)]:
        bets,summary=fractional_kelly_returns(favorite_audit,compound=compound)
        favorite_strategies[name]=summary
        bets.to_csv(run/('favorite_only_'+name+'_ledger.csv'),index=False)
    report['favorite_only_no_confidence_cutoff_comparison']=favorite_strategies
    report['notes'].append('Favorite-only comparison retains the original model-favored side rule; broad any-side comparison may select underdogs. Both disclosed, neither selected after results as validated.')
    (run/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));print('Saved:',run)

if __name__=='__main__':main()
