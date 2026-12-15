"""Fixed, chronological random-forest ablation using recovered detailed features."""
import hashlib,json,sys
from datetime import datetime,timezone
from pathlib import Path
import joblib,numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ufc_predictor.config import DATA_DIR,REPORT_DIR
from ufc_predictor.evaluation.forest_research import SymmetricForest,reverse_design
from ufc_predictor.evaluation.research import metrics,event_bootstrap
from ufc_predictor.evaluation.odd_calibration import OddCalibrator


def main():
    source=DATA_DIR/'notebook/detailed_rounds';path=source/'matchup_features.parquet';d=pd.read_parquet(path);d.event_date=pd.to_datetime(d.event_date)
    cfg=json.loads((source/'feature_columns.json').read_text());base=cfg['default_features'];added=cfg['breakdown_features'];specs={'forest_history_baseline':base,'forest_breakdowns':base+added}
    if len(d)!=6230 or len(added)!=30:raise ValueError('Dataset/feature scope changed; review protocol before running')
    lr_pointer=json.loads((REPORT_DIR/'detailed_round_research_latest.json').read_text());lr_dir=REPORT_DIR/lr_pointer['report_directory'];lr_protocol=json.loads((lr_dir/'protocol.json').read_text())
    if lr_protocol['data_sha256']['matchup_features.parquet']!=hashlib.sha256(path.read_bytes()).hexdigest():raise ValueError('Logistic comparison has stale inputs: run research_detailed_rounds.py first')
    now=datetime.now(timezone.utc);out=REPORT_DIR/'detailed_forest_research'/now.strftime('%Y%m%dT%H%M%S%fZ');out.mkdir(parents=True)
    coverage=json.loads((source/'coverage.json').read_text())
    protocol=dict(source_coverage={k:coverage.get(k) for k in ['direct_downloaded_fights','detailed_round_fights','round_rows','collection_status','full_site_collection_complete']},created_at=now.isoformat(),candidate_features=specs,forest_parameters=SymmetricForest().model.named_steps['classifier'].get_params(),training='Annual strictly forward folds 2017-2026; 2017-2018 seed prior-fold calibration; report 2019+.',feature_selection='Thirty pooled breakdown features selected using already-seen logistic development results; exploratory, not independent confirmation.',primary_comparison='Same-history forest baseline versus forest plus pooled breakdowns, identical labels and folds.',latest_card='October 10 excluded from retrospective evaluation; included in final model fit only.',input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),logistic_report=lr_pointer['report_directory'],code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).parents[1]/'src/ufc_predictor/evaluation/forest_research.py']},limitations=['2019-2024 development; 2025-2026 previously seen, not untouched holdout.','Accepted direct UFCStats checkpoints plus labeled stored history; partial collection, not full-site complete.','No hyperparameter search or automatic dashboard promotion. No new trustworthy ROI without executable timestamped prices and prospective settlement.','Training uses original audited decisive target labels. Supplemental fights supply prior inputs only.'])
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2,default=str));evaluation=d[d.event_date.lt('2026-10-10')];frames=[];folds=[];prior={n:[] for n in specs}
    for year in range(2017,2027):
        train=evaluation[evaluation.event_date<pd.Timestamp(year,1,1)];test=evaluation[evaluation.event_date.dt.year.eq(year)]
        if test.empty:continue
        assert train.event_date.max()<test.event_date.min()
        for name,cols in specs.items():
            model=SymmetricForest().fit(train[cols],train.target);p=model.probability(test[cols]);assert np.max(abs(p+model.probability(reverse_design(test[cols]))-1))<1e-12
            g=test[['fight_id','event_id','event_date','target','a_pre_observed_fights','b_pre_observed_fights']].copy();g['candidate']=name;g['probability']=p;g['train_end']=str(train.event_date.max().date());g['test_year']=year;g['calibrated_probability']=np.nan;g['calibration_end']=None
            if prior[name]:
                prev=pd.concat(prior[name]);cal=OddCalibrator().fit(prev.probability,prev.target);g['calibrated_probability']=cal.predict(p);g['calibration_end']=str(prev.event_date.max().date())
            frames.append(g);prior[name].append(g.copy());folds.append(dict(candidate=name,test_year=year,train_end=str(train.event_date.max().date()),n_train=len(train),**metrics(test.target,p)))
        print('Random forest forward folds complete:',year,flush=True)
    pred=pd.concat(frames,ignore_index=True);pred.to_csv(out/'all_oof_predictions.csv',index=False);evaluation_pred=pred[pred.test_year.ge(2019)].copy()
    lr=pd.read_csv(lr_dir/'all_oof_predictions.csv',parse_dates=['event_date','train_end','calibration_end']);lr=lr[lr.candidate.isin(['expanded_history_baseline','expanded_breakdowns']) & lr.test_year.ge(2019)]
    reference=evaluation_pred[evaluation_pred.candidate.eq('forest_history_baseline')][['fight_id','probability']].rename(columns={'probability':'baseline_probability'})
    combined=pd.concat([evaluation_pred,lr],ignore_index=True).merge(reference,on='fight_id',validate='many_to_one');rows=[]
    for name,g in combined.groupby('candidate'):
        for period,mask in [('development_2019_2024',g.test_year.le(2024)),('previously_seen_2025_2026',g.test_year.ge(2025)),('all_2019_2026',pd.Series(True,index=g.index))]:
            period_rows=g[mask];both=period_rows.a_pre_observed_fights.ge(2)&period_rows.b_pre_observed_fights.ge(2)
            for population,keep in [('all',pd.Series(True,index=period_rows.index)),('both_two_prior',both),('rookie_matchup',~both)]:
                sub=period_rows[keep];m=metrics(sub.target,sub.probability);b=metrics(sub.target,sub.baseline_probability);rows.append(dict(candidate=name,period=period,population=population,**m,calibrated_log_loss=metrics(sub.target,sub.calibrated_probability)['log_loss'],accuracy_change_vs_forest_baseline=m['accuracy']-b['accuracy'],log_loss_gain_vs_forest_baseline=b['log_loss']-m['log_loss'],**event_bootstrap(sub,sub.baseline_probability.to_numpy(),draws=5000)))
    pd.DataFrame(rows).to_csv(out/'model_comparison.csv',index=False);pd.DataFrame(folds).to_csv(out/'folds.csv',index=False);combined.to_csv(out/'evaluation_predictions.csv',index=False)
    importances=[]
    for name,cols in specs.items():
        model=SymmetricForest().fit(d[cols],d.target);oof=evaluation_pred[evaluation_pred.candidate.eq(name)];cal=OddCalibrator().fit(oof.probability,oof.target)
        joblib.dump(dict(model=model,calibrator=cal,feature_columns=cols,train_end=str(d.event_date.max().date()),training_rows=len(d),trained_at=now.isoformat(),source_protocol=str(out.relative_to(REPORT_DIR)),input_sha256=protocol['input_sha256'],status='detailed_forest_research_not_promoted'),out/(name+'.joblib'))
        importances.extend(dict(candidate=name,feature=c,importance=float(v),caveat='Training impurity importance; biased with correlated features and not evidence of predictive gain') for c,v in zip(cols,model.model.named_steps['classifier'].feature_importances_))
    pd.DataFrame(importances).to_csv(out/'training_feature_importance.csv',index=False)
    (REPORT_DIR/'detailed_forest_research_latest.json').write_text(json.dumps(dict(report_directory=str(out.relative_to(REPORT_DIR)),status='research_complete_not_promoted'),indent=2))
    print(pd.DataFrame(rows).query("period=='development_2019_2024' and population=='both_two_prior'")[['candidate','n','accuracy','log_loss','calibrated_log_loss']].to_string(index=False));print('SAVED',out)
if __name__=='__main__':main()
