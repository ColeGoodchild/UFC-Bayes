"""Diagnose existing chronological forecasts; no fitting or policy changes."""
import hashlib,json
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from ufc_predictor.config import REPORT_DIR


def summarize(g):
    p=g.favored_probability.to_numpy();y=g.won.astype(float).to_numpy();w=g.stake_dollars.to_numpy();market=g.market_probability.to_numpy()
    clip=lambda v:np.clip(v,1e-12,1-1e-12)
    loss=lambda v:-(y*np.log(clip(v))+(1-y)*np.log(1-clip(v)))
    stake=float(w.sum());profit=float(g.net_profit_dollars.sum())
    return dict(n=len(g),mean_probability=float(p.mean()),win_rate=float(y.mean()),overprediction_pp=float(100*(p-y).mean()),
        stake_weighted_overprediction_pp=float(100*np.average(p-y,weights=w)),model_brier=float(((p-y)**2).mean()),market_brier=float(((market-y)**2).mean()),
        model_log_loss=float(loss(p).mean()),market_log_loss=float(loss(market).mean()),stake=stake,profit=profit,roi=profit/stake,
        predicted_profit=float((w*(p*g.decimal_odds.to_numpy()-1)).sum()),
        mean_market_probability=float(market.mean()))


def main():
    source=REPORT_DIR/'policy_sensitivity'/'20261008T230849217922Z'
    dest=REPORT_DIR/'kelly_diagnostics'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');dest.mkdir(parents=True)
    files=[source/'p00_o00_kelly.csv',source/'p02_o02_kelly.csv'];summaries={};groups=[]
    for file in files:
        d=pd.read_csv(file);tag=file.stem
        ia=1/d.odds_a;ib=1/d.odds_b
        d['market_probability']=np.where(d.favored_side.eq('a'),ia/(ia+ib),ib/(ia+ib))
        d['exposure_fraction']=d.stake_dollars/d.opening_bankroll
        d['exposure_band']=pd.cut(d.exposure_fraction,[0,.005,.01,.015,1],labels=['<=0.5%','0.5-1%','1-1.5%','>1.5%'],include_lowest=True)
        d['probability_band']=pd.cut(d.favored_probability,[0,.6,.7,.8,1],labels=['<=60%','60-70%','70-80%','>80%'],include_lowest=True)
        d['estimated_ev_band']=pd.cut(d.quoted_ev,[0,.1,.2,1000],labels=['<=10%','10-20%','>20%'],include_lowest=True)
        d['market_disagreement_pp']=100*(d.favored_probability-d.market_probability)
        d['disagreement_band']=pd.cut(d.market_disagreement_pp,[-100,5,10,20,100],labels=['<=5pp','5-10pp','10-20pp','>20pp'])
        d['year']=pd.to_datetime(d.event_date).dt.year
        overall=summarize(d)
        # Event-cluster bootstrap describes weighted calibration error, not fresh significance.
        d['weighted_error']=d.stake_dollars*(d.favored_probability-d.won.astype(float))
        values=d.groupby('event_id').agg(weight=('stake_dollars','sum'),error=('weighted_error','sum')).to_numpy()
        sampled=values[np.random.default_rng(42).integers(0,len(values),size=(10000,len(values)))].sum(axis=1)
        overall['descriptive_weighted_overprediction_95ci_pp']=(100*np.quantile(sampled[:,1]/sampled[:,0],[.025,.975])).tolist()
        summaries[tag]=overall
        for column in ['year','exposure_band','probability_band','estimated_ev_band','disagreement_band']:
            for label,g in d.groupby(column,observed=True):groups.append(dict(scenario=tag,dimension=column,group=str(label),**summarize(g)))
        for (year,band),g in d.groupby(['year','disagreement_band'],observed=True):groups.append(dict(scenario=tag,dimension='year_x_disagreement',group=f'{year}:{band}',**summarize(g)))
        d.to_csv(dest/(tag+'_annotated.csv'),index=False)
    pd.DataFrame(groups).to_csv(dest/'group_metrics.csv',index=False)
    protocol=dict(source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        method='Fixed probability/exposure/EV/disagreement bins. Outcomes do not alter selections. Original model probability is used for calibration even in stressed-sizing ledger.',
        market='Paired proportional no-vig archive benchmark; not validated executable sportsbook prices.',
        limits=['Already inspected development period and retrospectively selected bets.','Market quote timestamps/bookmaker pairing not independently verified.','Within-year groups are descriptive and can be small; no causal diagnosis or automatic strategy optimization.','Probabilities and live policy unchanged.'])
    (dest/'protocol.json').write_text(json.dumps(protocol,indent=2));(dest/'summary.json').write_text(json.dumps(summaries,indent=2))
    print(json.dumps(summaries,indent=2));print(pd.DataFrame(groups).query("scenario=='p00_o00_kelly' and dimension in ['year','disagreement_band','exposure_band']")[['dimension','group','n','mean_probability','win_rate','stake','profit','roi']].to_string(index=False));print('Saved:',dest)

if __name__=='__main__':main()
