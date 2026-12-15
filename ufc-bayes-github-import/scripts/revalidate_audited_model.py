"""Fixed chronological calibration and conditional ROI, using audited CSV-ready data."""
import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from ufc_predictor.config import DATA_DIR,REPORT_DIR,MODEL_DIR
from ufc_predictor.evaluation.research import SymmetricCandidate,metrics,event_bootstrap
from ufc_predictor.evaluation.odd_calibration import OddCalibrator,odd_logit
from ufc_predictor.evaluation.archived_roi import match_archive,select_all_edge_bets,flat_returns,fractional_kelly_returns


def calibration_diagnostics(y,p):
    y=np.asarray(y);p=np.asarray(p);z=odd_logit(p).reshape(-1,1)
    diagnostic=LogisticRegression(C=1e6,max_iter=2000).fit(z,y)
    bins=[];ece=0
    for i in range(10):
        mask=(p>=i/10)&(p<(i+1)/10 if i<9 else p<=1);n=int(mask.sum())
        mean=float(p[mask].mean()) if n else None;rate=float(y[mask].mean()) if n else None
        if n:ece+=n/len(y)*abs(mean-rate)
        bins.append(dict(bin_low=i/10,bin_high=(i+1)/10,n=n,mean_probability=mean,observed_win_rate=rate))
    return dict(ece10=ece,calibration_slope=float(diagnostic.coef_[0,0]),calibration_intercept=float(diagnostic.intercept_[0])),bins


def bankroll_diagnostics(bets,initial=1000):
    if bets.empty:return dict(event_settled_max_drawdown_dollars=0,event_settled_max_drawdown_fraction=0,flat_funding_feasible=True)
    events=bets.groupby('event_date').agg(stake=('stake_dollars','sum'),profit=('net_profit_dollars','sum'))
    curve=np.r_[initial,initial+events.profit.cumsum().to_numpy()];peak=np.maximum.accumulate(curve)
    return dict(event_settled_max_drawdown_dollars=float((peak-curve).max()),event_settled_max_drawdown_fraction=float(((peak-curve)/peak).max()),flat_funding_feasible=bool((events.stake.to_numpy()<=curve[:-1]+1e-9).all()))


def profit_uncertainty(bets):
    if bets.empty:return None
    values=bets.groupby('event_date')[['stake_dollars','net_profit_dollars']].sum().to_numpy()
    if len(values)<2:return None
    sums=values[np.random.default_rng(42).integers(0,len(values),size=(5000,len(values)))].sum(axis=1)
    return np.quantile(sums[:,1]/sums[:,0],[.025,.975]).tolist()


def main():
    now=datetime.now(timezone.utc);out=REPORT_DIR/'audit_revalidation'/now.strftime('%Y%m%dT%H%M%S%fZ');out.mkdir(parents=True)
    source=DATA_DIR/'notebook';d=pd.read_parquet(source/'matchup_features.parquet');d.event_date=pd.to_datetime(d.event_date)
    config=json.loads((source/'feature_columns.json').read_text());base=config['default_features'];spec={'baseline':base,'round_history':base+config['round_features']}
    # Latest card's labels are available now. They are NOT a fresh test for a
    # model that was built after the event; evaluate it only using saved locks.
    evaluation=d[d.event_date.lt('2026-10-10')].copy()
    protocol=dict(created_at=now.isoformat(),data_sha256=hashlib.sha256((source/'matchup_features.parquet').read_bytes()).hexdigest(),feature_sets=spec,base_model='Fixed symmetric logistic regression C=1; no hyperparameter search',years=list(range(2017,2027)),reported_years=list(range(2019,2027)),calibration='Nonnegative symmetric logit-slope fit only on earlier-year out-of-sample predictions. 2017-2018 seed calibration for 2019.',roi_selection='Prespecified highest positive quoted-EV side, at most one side per fight. No minimum favorite probability. Two-prior population primary; all/rookies sensitivity.',roi_prices='Archived paired decimal prices; no independent timestamp, same-book or execution validation. Scrape time is not quote time.',roi_outcome_conflicts='Exact normalized name/date match independent of outcome. Retain matched prices and settle using audited UFC outcome; archive winner disagreements remain flagged. Excluding them is a separate sensitivity.',staking='Flat $10; fixed-reference and compounded quarter Kelly, $1000 initial/reference bankroll, 2% per bet and 5% per date caps. Frozen, not tuned on returns.',limitations=['Historical source revisions not as-of attested.','2019-2024 development and 2025-2026 previously seen data: no untouched test.','Latest 2026-10-10 card excluded from reconstructed historical comparisons. Original locked card scored separately.','Unknown statistics remain missing; observed outcome/experience history retained.','Binary model rows exclude draws/NC. Historical ROI describes the decisive-fight subset, not a complete settlement ledger for every historical matchup.','One model comparison and repeated subgroups are exploratory; CIs descriptive.'])
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2));frames=[];folds=[];history={k:[] for k in spec}
    for year in range(2017,2027):
        train=evaluation[evaluation.event_date<pd.Timestamp(year,1,1)];test=evaluation[evaluation.event_date.dt.year.eq(year)]
        if test.empty:continue
        assert train.event_date.max()<test.event_date.min()
        for name,cols in spec.items():
            model=SymmetricCandidate('symmetric_baseline').fit(train[cols],train.target);p=model.probability(test[cols])
            assert np.max(abs(p+model.probability(-test[cols])-1))<1e-10
            g=test[['fight_id','event_id','event_date','target','a_pre_observed_fights','b_pre_observed_fights','a_prior_stat_coverage','b_prior_stat_coverage']].copy();g['model']=name;g['raw_probability']=p;g['train_end']=str(train.event_date.max().date());g['test_year']=year
            if history[name]:
                past=pd.concat(history[name]);cal=OddCalibrator().fit(past.raw_probability,past.target);q=cal.predict(p)
                assert np.max(abs(q+cal.predict(1-p)-1))<1e-10
                g['calibrated_probability']=q;g['calibrator_slope']=cal.slope_;g['calibration_end']=str(past.event_date.max().date());g['calibration_n']=len(past)
            else:g['calibrated_probability']=np.nan;g['calibrator_slope']=np.nan;g['calibration_end']=None;g['calibration_n']=0
            history[name].append(g.copy())
            frames.append(g);folds.append(dict(model=name,test_year=year,n_train=len(train),n_test=len(test),**metrics(test.target,p)))
        print('Year-forward models and calibration complete:',year,flush=True)
    pred=pd.concat(frames,ignore_index=True);pred.to_csv(out/'all_oof_predictions.csv',index=False)
    long=[]
    for label,column in [('raw','raw_probability'),('calibrated','calibrated_probability')]:
        g=pred[pred.test_year.ge(2019)].copy();g['probability']=g[column];g['calibration']=label;g['candidate']=g.model+'_'+label;long.append(g)
    predictions=pd.concat(long,ignore_index=True);predictions.to_csv(out/'evaluation_predictions.csv',index=False)
    summaries=[];bins=[]
    for candidate,g in predictions.groupby('candidate'):
        for period,mask in [('development_2019_2024',g.test_year.le(2024)),('previously_seen_2025_2026',g.test_year.ge(2025)),('all_2019_2026',pd.Series(True,index=g.index))]:
            period_rows=g[mask]
            both=period_rows.a_pre_observed_fights.ge(2)&period_rows.b_pre_observed_fights.ge(2)
            for population,m in [('all',pd.Series(True,index=period_rows.index)),('both_two_prior',both),('rookie_matchup',~both)]:
                sub=period_rows[m];extra,b=calibration_diagnostics(sub.target,sub.probability)
                reference=sub.raw_probability.to_numpy()
                summaries.append(dict(candidate=candidate,period=period,population=population,**metrics(sub.target,sub.probability),**extra,**event_bootstrap(sub,reference,draws=5000)))
                bins.extend(dict(candidate=candidate,period=period,population=population,**r) for r in b)
    pd.DataFrame(summaries).to_csv(out/'calibration_summary.csv',index=False);pd.DataFrame(bins).to_csv(out/'calibration_bins.csv',index=False);pd.DataFrame(folds).to_csv(out/'folds.csv',index=False)
    fights=pd.read_csv(source/'fights.csv');names=pd.read_csv(source/'fighters.csv').set_index('fighter_id').fighter_name
    archive=pd.read_csv(DATA_DIR/'external/odds_raw.csv');prices,unmatched=match_archive(archive,fights,names)
    prices.to_csv(out/'matched_archived_prices.csv',index=False);unmatched.to_csv(out/'unmatched_archive_rows.csv',index=False)
    roi=[];coverage=[];market=[]
    for candidate,g in predictions.groupby('candidate'):
        g=g.copy();joined=g.merge(prices,on='fight_id',how='left',validate='one_to_one')
        matched=joined[joined.odds_a.notna()]
        if len(matched):
            p=(1/matched.odds_a)/(1/matched.odds_a+1/matched.odds_b)
            market.append(dict(candidate=candidate,series='model',**metrics(matched.target,matched.probability)))
            market.append(dict(candidate=candidate,series='margin_normalized_market',**metrics(matched.target,p)))
        for population in ['both_two_prior','all','rookie_matchup']:
            both=g.a_pre_observed_fights.ge(2)&g.b_pre_observed_fights.ge(2)
            pop=g[both] if population=='both_two_prior' else g[~both] if population=='rookie_matchup' else g
            # The existing selection function enforces two prior bouts. For the
            # explicit all/rookie sensitivity only, bypass that gate on a COPY.
            working=pop.copy();working['original_a_observed']=working.a_pre_observed_fights;working['original_b_observed']=working.b_pre_observed_fights
            if population!='both_two_prior':working[['a_pre_observed_fights','b_pre_observed_fights']]=2
            audit=select_all_edge_bets(working,prices)
            # Do not select prices using the observed outcome agreement.
            conflict=audit.status.eq('archive_outcome_mismatch')
            audit.loc[conflict,'status']=np.where(audit.loc[conflict,'quoted_ev'].gt(0),'selected','no_positive_quoted_ev')
            audit['a_pre_observed_fights']=audit.original_a_observed;audit['b_pre_observed_fights']=audit.original_b_observed
            label=candidate+'__'+population;folder=out/'roi'/label;folder.mkdir(parents=True)
            audit.to_csv(folder/'coverage.csv',index=False)
            coverage.append(dict(candidate=candidate,population=population,total_predictions=len(pop),valid_price_covered=int(audit.odds_a.notna().sum()),missing_prices=int(audit.odds_a.isna().sum()),archive_outcome_disagreements=int(audit.archive_outcome_agrees.eq(False).sum()),selected=int(audit.status.eq('selected').sum()),no_positive_ev=int(audit.status.eq('no_positive_quoted_ev').sum())))
            flat,events,s=flat_returns(audit);flat.to_csv(folder/'flat_10_ledger.csv',index=False);events.to_csv(folder/'flat_event_returns.csv',index=False)
            roi.append(dict(candidate=candidate,population=population,strategy='flat_10',**(s | bankroll_diagnostics(flat))))
            for strategy,compound in [('fixed_reference_quarter_kelly',False),('compounded_quarter_kelly',True)]:
                bets,s=fractional_kelly_returns(audit,compound=compound);bets.to_csv(folder/(strategy+'_ledger.csv'),index=False)
                stake=bets.stake_dollars.sum();stress=np.where(bets.won,bets.stake_dollars*(bets.decimal_odds-1)*.98,-bets.stake_dollars).sum()
                roi.append(dict(candidate=candidate,population=population,strategy=strategy,bets=len(bets),wins=int(bets.won.sum()),losses=int((~bets.won).sum()),stressed_roi=float(stress/stake) if stake else None,descriptive_event_bootstrap_roi_95ci=profit_uncertainty(bets),**(s | bankroll_diagnostics(bets))))
            # Outcome-conflict exclusion sensitivity: never the main estimate.
            sensitivity=audit.copy();sensitivity.loc[sensitivity.archive_outcome_agrees.eq(False),'status']='archive_outcome_mismatch'
            _,_,excluded=flat_returns(sensitivity);(folder/'outcome_conflict_sensitivity.json').write_text(json.dumps(excluded,indent=2))
    pd.DataFrame(roi).to_csv(out/'roi_summary.csv',index=False);pd.DataFrame(coverage).to_csv(out/'roi_coverage.csv',index=False);pd.DataFrame(market).to_csv(out/'market_benchmark.csv',index=False)
    # Refit AFTER all comparisons. This candidate includes the latest card and
    # is explicitly a new version, never substituted into earlier prediction locks.
    final=SymmetricCandidate('symmetric_baseline').fit(d[base],d.target)
    oof=pred[pred.model.eq('baseline')];cal=OddCalibrator().fit(oof.raw_probability,oof.target)
    bundle=dict(model=final,calibrator=cal,feature_columns=base,train_end=str(d.event_date.max().date()),trained_at=now.isoformat(),status='audited_research_candidate_not_promoted',training_rows=len(d),latest_card_included=True,calibration_outcome_cutoff=str(oof.event_date.max().date()),data_sha256=protocol['data_sha256'],evaluation_report=str(out.relative_to(REPORT_DIR)))
    joblib.dump(bundle,out/'audited_research_model.joblib')
    (REPORT_DIR/'audit_revalidation_latest.json').write_text(json.dumps(dict(report_directory=str(out.relative_to(REPORT_DIR)),notebook_directory='data/notebook',status='retrospective_revalidation_complete_no_profitability_claim'),indent=2))
    print('SAVED',out)
    print(pd.DataFrame(summaries).query("candidate in ['baseline_raw','baseline_calibrated'] and period=='development_2019_2024' and population=='both_two_prior'")[['candidate','n','accuracy','log_loss','brier','ece10','calibration_slope']].to_string(index=False))
    print(pd.DataFrame(roi).query("candidate in ['baseline_raw','baseline_calibrated'] and population=='both_two_prior'")[['candidate','strategy','bets','roi','net_profit_dollars','total_staked_dollars']].to_string(index=False))

if __name__=='__main__':main()
