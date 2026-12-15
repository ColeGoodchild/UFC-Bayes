"""Publish all prespecified scenarios; do not select the best backtest."""
import hashlib,json
from datetime import datetime,timezone
import pandas as pd
from ufc_predictor.config import DATA_DIR,PROCESSED_DIR,REPORT_DIR
from ufc_predictor.evaluation.archived_roi import match_archive,flat_returns,fractional_kelly_returns
from ufc_predictor.evaluation.sensitivity import conservative_selection


def main():
    source=REPORT_DIR/'research'/'20261008T215727342667Z'/'chronological_predictions.parquet'
    pred=pd.read_parquet(source);pred=pred[(pred.candidate=='baseline')&(pred.training=='all_history')].copy()
    archive=DATA_DIR/'external'/'odds_raw.csv'
    names=pd.read_parquet(PROCESSED_DIR/'fighters.parquet').set_index('fighter_id').fighter_name
    prices,_=match_archive(pd.read_csv(archive),pd.read_parquet(PROCESSED_DIR/'fights.parquet'),names)
    now=datetime.now(timezone.utc);dest=REPORT_DIR/'policy_sensitivity'/now.strftime('%Y%m%dT%H%M%S%fZ');dest.mkdir(parents=True)
    protocol=dict(created_at=now.isoformat(),probability_haircuts=[0,.02,.05],winning_payout_haircuts=[0,.02,.05],minimum_expected_return=.05,
        selection='Original model-favored side; both fighters >=2 observed prior UFC bouts; no confidence cutoff.',
        candidate_for_future_design={'probability_haircut':.02,'payout_haircut':.02},
        candidate_rationale='Modest fixed stress scenario designated before this run, not chosen by maximizing return. Heuristic, not a confidence bound.',
        interpretation='Probability haircuts alter selection and sizing, not historical outcomes. Payout haircuts alter selection, sizing and winning payouts.',
        inputs={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source,archive]},
        limitations=['Already inspected development predictions; unverified archived price timing.','Archive does not establish DraftKings/FanDuel price availability.','Missing price coverage remains excluded; no fresh profitability claim.'])
    (dest/'protocol.json').write_text(json.dumps(protocol,indent=2))
    summaries=[];yearly=[]
    for ph in protocol['probability_haircuts']:
        for oh in protocol['winning_payout_haircuts']:
            a=conservative_selection(pred,prices,ph,oh);tag=f'p{int(ph*100):02d}_o{int(oh*100):02d}'
            a.to_csv(dest/(tag+'_coverage.csv'),index=False)
            flat,_,fs=flat_returns(a,stress=0);kelly,ks=fractional_kelly_returns(a)
            flat.to_csv(dest/(tag+'_flat.csv'),index=False);kelly.to_csv(dest/(tag+'_kelly.csv'),index=False)
            summaries.append(dict(scenario=tag,probability_haircut=ph,payout_haircut=oh,bets=fs['bets'],wins=fs['wins'],flat_staked=fs['total_staked_dollars'],flat_profit=fs['net_profit_dollars'],flat_roi=fs['roi'],flat_ci=fs['descriptive_event_bootstrap_roi_95ci'],flat_max_drawdown=fs['event_settled_max_drawdown_dollars'],kelly_profit=ks['net_profit_dollars'],kelly_roi=ks['roi'],kelly_ending_bankroll=ks['ending_bankroll_dollars']))
            for strategy,frame in [('flat',flat),('kelly',kelly)]:
                for year,g in frame.groupby(pd.to_datetime(frame.event_date).dt.year):
                    stake=float(g.stake_dollars.sum());profit=float(g.net_profit_dollars.sum())
                    yearly.append(dict(scenario=tag,strategy=strategy,year=int(year),bets=len(g),stake=stake,profit=profit,roi=profit/stake if stake else None))
    pd.DataFrame(yearly).to_csv(dest/'yearly.csv',index=False)
    (dest/'summary.json').write_text(json.dumps(dict(scenarios=summaries,demonstrated_positive_return=False),indent=2))
    print(pd.DataFrame(summaries)[['scenario','bets','flat_profit','flat_roi','kelly_profit','kelly_roi']].to_string(index=False));print('Saved:',dest)

if __name__=='__main__':main()
