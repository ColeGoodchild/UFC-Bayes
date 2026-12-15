"""Audit the 76.4% confidence subset using the free archived price assumptions."""
import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd
from ufc_predictor.config import DATA_DIR,PROCESSED_DIR,REPORT_DIR
from ufc_predictor.evaluation.archived_roi import match_archive,select_bets,flat_returns,fractional_kelly_returns


def main():
    source=REPORT_DIR/'research'/'20261008T215727342667Z'/'chronological_predictions.parquet'
    pred=pd.read_parquet(source);pred=pred[(pred.candidate=='baseline')&(pred.training=='all_history')].copy()
    prices_file=DATA_DIR/'external'/'odds_raw.csv';archive=pd.read_csv(prices_file)
    fights=pd.read_parquet(PROCESSED_DIR/'fights.parquet');names=pd.read_parquet(PROCESSED_DIR/'fighters.parquet').set_index('fighter_id').fighter_name
    prices,unmatched=match_archive(archive,fights,names)
    audit=select_bets(pred,prices,minimum_probability=.7,minimum_ev=0)
    bets,events,summary=flat_returns(audit,stake=10)
    candidate=audit[audit.qualified_confidence]
    summary.update(total_development_fights=len(pred),confidence_qualified=len(candidate),confidence_subset_wins=int(candidate.won.sum()),
        price_covered=int(candidate.odds_a.notna().sum()),missing_prices=int(candidate.status.eq('missing_valid_price').sum()),
        archived_outcome_mismatches=int(candidate.status.eq('archive_outcome_mismatch').sum()),
        price_covered_without_edge=int(candidate.status.eq('no_positive_quoted_ev').sum()),
        bet_start=str(bets.event_date.min()),bet_end=str(bets.event_date.max()),
        rule='Both fighters >=2 observed prior UFC bouts; favored probability >=70%; positive quoted EV p*decimal_odds-1>0; one $10 single per qualifying fight.',
        complete_all_fights_roi_available=False,cloud_productization_gate='paused')
    run=REPORT_DIR/'selective_roi'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');run.mkdir(parents=True)
    protocol=dict(created_at=datetime.now(timezone.utc).isoformat(),study_type='Retrospective exploratory archived-price simulation',
        hashes={str(p.relative_to(DATA_DIR.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source,prices_file]},
        threshold=.7,minimum_ev=0,flat_stake_dollars=10,
        variable_sizing_condition='Run once only if flat net profit <=0; fixed quarter Kelly, illustrative $1000 bankroll, 2% per-bet and 5% per-date caps. No tuning.',
        notes=['Scrape timestamps are not historical quote timestamps. No invented decision timestamps.',
               'Current prices, archived fighter aggregates and archive result labels are not used as model features.'])
    (run/'protocol.json').write_text(json.dumps(protocol,indent=2))
    audit.to_csv(run/'fight_coverage_audit.csv',index=False);unmatched.to_csv(run/'unmatched_archive_rows.csv',index=False)
    bets.to_csv(run/'flat_10_bet_ledger.csv',index=False);events.to_csv(run/'event_returns.csv',index=False)
    bets.assign(year=pd.to_datetime(bets.event_date).dt.year).groupby('year').agg(bets=('fight_id','size'),staked=('stake_dollars','sum'),profit=('net_profit_dollars','sum')).assign(roi=lambda d:d.profit/d.staked).to_csv(run/'year_returns.csv')
    if summary['net_profit_dollars']<=0 and summary['bets']:
        variable,variable_summary=fractional_kelly_returns(audit)
        variable.to_csv(run/'fractional_kelly_ledger.csv',index=False)
        (run/'fractional_kelly_summary.json').write_text(json.dumps(variable_summary,indent=2))
        summary['variable_sizing']='Compared once under fixed parameters; never deployed.'
    else:summary['variable_sizing']='Not triggered: flat archived-price simulation is positive; no need to switch sizing to rescue this result.'
    (run/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));print('Saved:',run)

if __name__=='__main__':main()
