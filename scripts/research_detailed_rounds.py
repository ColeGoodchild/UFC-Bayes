"""Fixed annual comparisons of both per-round table feature families."""
import hashlib,json,sys
from datetime import datetime,timezone
from pathlib import Path
import joblib,numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ufc_predictor.config import DATA_DIR,REPORT_DIR
from ufc_predictor.features.asof import STAT_KEYS,build_snapshots,build_matchups
from ufc_predictor.features.detailed_round_history import add_detailed_features
from ufc_predictor.evaluation.research import SymmetricCandidate,metrics,event_bootstrap
from ufc_predictor.evaluation.odd_calibration import OddCalibrator


def main():
    source=DATA_DIR/'notebook/detailed_rounds';f=pd.read_parquet(source/'fight_history_full.parquet');f.event_date=pd.to_datetime(f.event_date);f.loc[f.method.str.startswith('TKO',na=False),'method']='KO/TKO'
    rounds=pd.read_parquet(source/'fighter_rounds_full.parquet')
    grouped=rounds.groupby(['fight_id','fighter_id'])[STAT_KEYS].agg(lambda x:x.sum(min_count=len(x))).reset_index()
    paired=pd.concat([f[['fight_id','fighter_a_id']].rename(columns={'fighter_a_id':'fighter_id'}),f[['fight_id','fighter_b_id']].rename(columns={'fighter_b_id':'fighter_id'})]);totals=paired.merge(grouped,on=['fight_id','fighter_id'],how='left',validate='one_to_one')
    snapshots=build_snapshots(f,totals);extended=build_matchups(f,snapshots)
    original=pd.read_parquet(DATA_DIR/'notebook/matchup_features.parquet');original.event_date=pd.to_datetime(original.event_date)
    config=json.loads((DATA_DIR/'notebook/feature_columns.json').read_text());base=config['default_features']
    # Keep exactly the same target fights/outcomes as the previous audit.
    d=original.copy().set_index('fight_id');extended=extended.set_index('fight_id').loc[d.index]
    assert d.target.equals(extended.target)
    for col in base:
        if col in extended:d[col]=extended[col]
    for side in ['a','b']:
        for col in ['pre_observed_fights','pre_stat_fights']:
            d[side+'_'+col]=extended[side+'_'+col]
        d[side+'_prior_stat_coverage']=d[side+'_pre_stat_fights']/d[side+'_pre_observed_fights'].replace(0,np.nan);d[side+'_rookie']=d[side+'_pre_observed_fights'].lt(2)
    d['rookie_matchup']=d.a_rookie|d.b_rookie;d=d.reset_index();d,full=add_detailed_features(d,f,rounds)
    rfeatures=[c for c in full if c.startswith('detailed_prior_r')];bfeatures=[c for c in full if c not in rfeatures]
    specs={'original_audited_baseline':base,'expanded_history_baseline':base,'expanded_rounds':base+rfeatures,'expanded_breakdowns':base+bfeatures,'expanded_full_rounds':base+full,'expanded_full_regularized':base+full}
    d.to_csv(source/'matchup_features.csv',index=False);d.to_parquet(source/'matchup_features.parquet',index=False)
    (source/'feature_columns.json').write_text(json.dumps(dict(default_features=base,detailed_features=full,round_specific_features=rfeatures,breakdown_features=bfeatures,target='target',symmetric_features=base+full,excluded_metadata=[c for c in d if c not in base+full],strict_rule='Use only strictly earlier event dates. All same-date snapshots precede all updates.',exposure_caveat='Rounds 3-5 statistics are conditional on reaching those rounds; not a causal measure of fatigue. Late-round missing evidence is not equivalent to poor performance.'),indent=2))
    dictionary=[]
    for c in full:
        dictionary.append(dict(feature=c,definition='A minus B prior-history '+c.removeprefix('detailed_prior_'),rate_rule='Per minute for strikes; per 15 minutes for takedowns, knockdowns, submission attempts and reversals. Rates use five-minute denominator shrinkage. Accuracy uses (landed+1)/(attempts+2); control uses +300 seconds; target shares use (landed+1)/(significant landed+3). log_minutes and log_rounds expose prior evidence quantity.',same_day_available=False,source='Accepted paired prior round rows; breakdown fields require both fighter rows valid.'))
    pd.DataFrame(dictionary).to_csv(source/'feature_dictionary.csv',index=False)
    now=datetime.now(timezone.utc);out=REPORT_DIR/'detailed_round_research'/now.strftime('%Y%m%dT%H%M%S%fZ');out.mkdir(parents=True)
    coverage=json.loads((source/'coverage.json').read_text())
    protocol=dict(source_coverage={k:coverage.get(k) for k in ['direct_downloaded_fights','detailed_round_fights','round_rows','collection_status','full_site_collection_complete']},created_at=now.isoformat(),feature_sets=specs,primary_comparison='expanded_history_baseline versus expanded_full_rounds: identical history, training labels, dates and populations; only detailed features differ',training='Annual forward folds, 2017-2026. 2017-2018 seed symmetric calibration. Report 2019+. No random split, feature search or parameter grid.',regularization='C=1 baseline/full; one fixed C=0.1 full-feature sensitivity.',target_fights='Original 6230 audited decisive fights; supplementary source fights supply prior history only, not new target labels.',latest_card='2026-10-10 excluded from reconstructed evaluation, included only in final retraining. Original frozen card forecasts preserved.',data_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [source/'fighter_rounds_full.parquet',source/'fight_history_full.parquet',source/'matchup_features.parquet']},limitations=['Direct UFCStats checkpoints are accepted where available; remaining history uses labeled stored mirrors. The collection is partial, not full-site complete.','Extra source history, source revisions and profile snapshots are retrospective, not historically time-attested.','2019-2024 is development data; 2025-2026 outcomes were previously inspected, not an untouched holdout.','Late-round exposure is survivor-conditioned.','Ablations and regularization sensitivity are exploratory. No candidate automatically replaces dashboard forecasts or registers paper bets.'])
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2));frames=[];folds=[];prior={k:[] for k in specs}
    original=original.set_index('fight_id').loc[d.fight_id].reset_index()
    evaluation=d[d.event_date.lt('2026-10-10')].copy()
    for year in range(2017,2027):
        train=evaluation[evaluation.event_date<pd.Timestamp(year,1,1)];test=evaluation[evaluation.event_date.dt.year.eq(year)]
        if test.empty:continue
        assert train.event_date.max()<test.event_date.min()
        for name,cols in specs.items():
            source_matrix=original.set_index('fight_id') if name=='original_audited_baseline' else d.set_index('fight_id')
            X=source_matrix.loc[train.fight_id,cols];Y=source_matrix.loc[test.fight_id,cols]
            model=SymmetricCandidate('symmetric_regularized' if name.endswith('regularized') else 'symmetric_baseline').fit(X,train.target);p=model.probability(Y)
            assert np.max(abs(p+model.probability(-Y)-1))<1e-10
            g=test[['fight_id','event_id','event_date','target','a_pre_observed_fights','b_pre_observed_fights']].copy();g['candidate']=name;g['probability']=p;g['train_end']=str(train.event_date.max().date());g['test_year']=year;g['calibrated_probability']=np.nan;g['calibration_end']=None
            if prior[name]:
                previous=pd.concat(prior[name]);cal=OddCalibrator().fit(previous.probability,previous.target);g['calibrated_probability']=cal.predict(p);g['calibration_end']=str(previous.event_date.max().date())
            prior[name].append(g.copy());frames.append(g);folds.append(dict(candidate=name,test_year=year,n_train=len(train),n_test=len(test),**metrics(test.target,p)))
        print('Year-forward detailed comparisons complete:',year,flush=True)
    pred=pd.concat(frames);pred.to_csv(out/'all_oof_predictions.csv',index=False);pred=pred[pred.test_year.ge(2019)].copy();baseline=pred[pred.candidate.eq('expanded_history_baseline')][['fight_id','probability']].rename(columns={'probability':'baseline_probability'});pred=pred.merge(baseline,on='fight_id',validate='many_to_one');summary=[]
    for name,g in pred.groupby('candidate'):
        for period,mask in [('development_2019_2024',g.test_year.le(2024)),('previously_seen_2025_2026',g.test_year.ge(2025)),('all_2019_2026',pd.Series(True,index=g.index))]:
            period_rows=g[mask];both=period_rows.a_pre_observed_fights.ge(2)&period_rows.b_pre_observed_fights.ge(2)
            for population,keep in [('all',pd.Series(True,index=period_rows.index)),('both_two_prior',both),('rookie_matchup',~both)]:
                sub=period_rows[keep];m=metrics(sub.target,sub.probability);b=metrics(sub.target,sub.baseline_probability)
                summary.append(dict(candidate=name,period=period,population=population,**m,accuracy_change_vs_same_history_baseline=m['accuracy']-b['accuracy'],log_loss_gain_vs_same_history_baseline=b['log_loss']-m['log_loss'],calibrated_log_loss=metrics(sub.target,sub.calibrated_probability)['log_loss'],**event_bootstrap(sub,sub.baseline_probability.to_numpy(),draws=5000)))
    pd.DataFrame(summary).to_csv(out/'model_comparison.csv',index=False);pd.DataFrame(folds).to_csv(out/'folds.csv',index=False);pred.to_csv(out/'evaluation_predictions.csv',index=False)
    # All fixed candidates are saved after evaluation, with latest outcomes. No
    # retrospective winner selection is promoted to the dashboard.
    for name in ['expanded_history_baseline','expanded_breakdowns','expanded_full_rounds','expanded_full_regularized']:
        cols=specs[name];model=SymmetricCandidate('symmetric_regularized' if name.endswith('regularized') else 'symmetric_baseline').fit(d[cols],d.target);oof=pred[pred.candidate.eq(name)];cal=OddCalibrator().fit(oof.probability,oof.target)
        joblib.dump(dict(model=model,calibrator=cal,feature_columns=cols,train_end=str(d.event_date.max().date()),status='detailed_round_research_not_promoted',trained_at=now.isoformat(),training_rows=len(d),target_cutoff='2026-10-10',source_protocol=str(out.relative_to(REPORT_DIR))),out/(name+'.joblib'))
    (REPORT_DIR/'detailed_round_research_latest.json').write_text(json.dumps(dict(report_directory=str(out.relative_to(REPORT_DIR)),status='research_complete_not_promoted'),indent=2))
    print('SAVED',out);print(pd.DataFrame(summary).query("period=='development_2019_2024' and population=='both_two_prior'")[['candidate','n','accuracy','log_loss','log_loss_gain_vs_same_history_baseline']].to_string(index=False))
if __name__=='__main__':main()
