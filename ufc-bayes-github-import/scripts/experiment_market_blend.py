"""Compare fixed prior-year-trained market combination against matched baselines."""
import argparse,hashlib,json
from datetime import datetime,timezone
import pandas as pd
from ufc_predictor.config import DATA_DIR,PROCESSED_DIR,REPORT_DIR
from ufc_predictor.evaluation.archived_roi import match_archive,flat_returns,fractional_kelly_returns
from ufc_predictor.evaluation.market_blend import year_forward
from ufc_predictor.evaluation.research import metrics,event_bootstrap,calibration_table
from ufc_predictor.evaluation.sensitivity import conservative_selection


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--exclude-underround',action='store_true');args=parser.parse_args()
    source=REPORT_DIR/'research'/'20261008T215727342667Z'/'chronological_predictions.parquet'
    predictions=pd.read_parquet(source);pred=predictions[(predictions.candidate=='baseline')&(predictions.training=='all_history')].copy()
    archive=DATA_DIR/'external'/'odds_raw.csv';fights=pd.read_parquet(PROCESSED_DIR/'fights.parquet');names=pd.read_parquet(PROCESSED_DIR/'fighters.parquet').set_index('fighter_id').fighter_name
    prices,_=match_archive(pd.read_csv(archive),fights,names)
    eligible=pred[pred.a_pre_observed_fights.ge(2)&pred.b_pre_observed_fights.ge(2)]
    data=eligible.merge(prices,on='fight_id',how='inner',validate='one_to_one')
    if not data.archive_outcome_agrees.all():raise ValueError('Review mismatched archive outcomes')
    underround=(1/data.odds_a+1/data.odds_b)<1-1e-10
    original_coverage=len(data);underround_count=int(underround.sum())
    if args.exclude_underround:data=data.loc[~underround].copy()
    data['market_probability']=(1/data.odds_a)/(1/data.odds_a+1/data.odds_b)
    now=datetime.now(timezone.utc);dest=REPORT_DIR/'market_blend'/now.strftime('%Y%m%dT%H%M%S%fZ');dest.mkdir(parents=True)
    protocol=dict(created_at=now.isoformat(),exclude_underround=args.exclude_underround,underround_pairs_in_covered_data=underround_count,model='No-intercept logistic on baseline and market logits, C=1 fixed, symmetric augmentation with half weights; no threshold/weight search.',
        comparators=['baseline','market','calibrated_market','blend'],primary='Matched log loss on all eligible covered test fights; compare blend to market and calibrated market to isolate baseline added value.',
        split='2019 warm-up; expanding strictly earlier years train each 2020–2023 fold; original baseline forecasts are out-of-time.',
        paper_policy='Each candidate favored side, >=5% expected return; $10 flat and quarter Kelly ($1000, 2% per fight, 5% per date). Repeat fixed 2pp/2% stress.',
        limitations=['Retrospective development analysis, not untouched validation.','Quote timestamps and bookmaker availability unverified; no DraftKings/FanDuel execution claim.','2019 not evaluated; no matched archive prices for 2024.','No deployment or existing lock modification.'],
        inputs={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source,archive]})
    (dest/'protocol.json').write_text(json.dumps(protocol,indent=2))
    test,folds=year_forward(data);test.to_parquet(dest/'chronological_predictions.parquet',index=False)
    summary=dict(history_eligible=len(eligible),price_covered=original_coverage,underround_pairs_excluded=original_coverage-len(data),missing_prices=len(eligible)-original_coverage,warmup_n=int(data.year.eq(2019).sum()),test_n=len(test),folds=folds,models={})
    years=[]
    price_columns=list(prices.columns)
    for name in protocol['comparators']:
        p=test[name];evaluation=test[['event_id','target']].assign(probability=p)
        result=metrics(test.target,p)
        result['paired_vs_market']=event_bootstrap(evaluation,test.market,draws=10000)
        result['paired_vs_calibrated_market']=event_bootstrap(evaluation,test.calibrated_market,draws=10000)
        calibration_table(evaluation).to_csv(dest/(name+'_calibration.csv'),index=False)
        for year,g in test.groupby('year'):years.append(dict(model=name,year=int(year),**metrics(g.target,g[name])))
        result['paper']={}
        for tag,ph,oh in [('original',0,0),('stress_2pp_2pct',.02,.02)]:
            base=test.drop(columns=[c for c in price_columns if c!='fight_id']).copy();base['probability']=p
            audit=conservative_selection(base,prices,ph,oh)
            flat,_,fs=flat_returns(audit,stress=0);kelly,ks=fractional_kelly_returns(audit)
            audit.to_csv(dest/(name+'_'+tag+'_coverage.csv'),index=False)
            flat.to_csv(dest/(name+'_'+tag+'_flat.csv'),index=False);kelly.to_csv(dest/(name+'_'+tag+'_kelly.csv'),index=False)
            result['paper'][tag]=dict(flat=fs,kelly=ks)
        summary['models'][name]=result
    pd.DataFrame(years).to_csv(dest/'year_metrics.csv',index=False)
    summary['demonstrated_positive_return']=False
    (dest/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k!='models'},indent=2))
    for name,m in summary['models'].items():print(name,json.dumps(dict(accuracy=m['accuracy'],log_loss=m['log_loss'],brier=m['brier'],gain_vs_market=m['paired_vs_market']['log_loss_gain_vs_baseline_95ci'],paper={t:dict(bets=r['flat']['bets'],flat_profit=r['flat']['net_profit_dollars'],flat_roi=r['flat']['roi'],kelly_profit=r['kelly']['net_profit_dollars'],kelly_roi=r['kelly']['roi']) for t,r in m['paper'].items()})))
    print('Saved:',dest)

if __name__=='__main__':main()
