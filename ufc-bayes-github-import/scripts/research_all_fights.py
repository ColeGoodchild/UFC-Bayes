"""All-population prespecified research-family comparisons, with prior-year selection."""
import sys,json,hashlib
from datetime import datetime,timezone
from pathlib import Path
import joblib,numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ufc_predictor.config import DATA_DIR,REPORT_DIR
from ufc_predictor.features.research_round_signals import add_research_round_signals
from ufc_predictor.evaluation.research import SymmetricCandidate,metrics,event_bootstrap
from ufc_predictor.evaluation.odd_calibration import OddCalibrator

def main():
    source=DATA_DIR/'notebook/selection';d=pd.read_parquet(source/'matchup_features.parquet');d.event_date=pd.to_datetime(d.event_date);config=json.loads((source/'feature_columns.json').read_text());base=config['main_features'];families=dict(config['signal_groups'])
    raw=DATA_DIR/'notebook/detailed_rounds';f=pd.read_parquet(raw/'fight_history_full.parquet');r=pd.read_parquet(raw/'fighter_rounds_full.parquet');d,new=add_research_round_signals(d,f,r)
    families['round1_to_3']=[c for c in d if c.startswith('round_prior_')];families['five_round_phase']=[c for c in new if c.startswith('research_prior_late_')];families['round1_knockdown_conversion']=[c for c in new if not c.startswith('research_prior_late_')]
    specs={'main_pooled_57':base,**{name:list(dict.fromkeys(base+cols)) for name,cols in families.items()}};all_cols=list(dict.fromkeys(base+sum(families.values(),[])));specs['all_supported']=all_cols;specs['all_supported_regularized']=all_cols
    now=datetime.now(timezone.utc);out=REPORT_DIR/'all_fight_research'/now.strftime('%Y%m%dT%H%M%S%fZ');out.mkdir(parents=True);dest=DATA_DIR/'notebook/all_fight_research';dest.mkdir(exist_ok=True);d.to_parquet(dest/'matchup_features.parquet',index=False);d.to_csv(dest/'matchup_features.csv',index=False)
    (dest/'feature_columns.json').write_text(json.dumps(dict(families=families,candidate_sets=specs,target='target',new_features=new,unavailable=['Comprehensive weight-cut/short-notice/foul-pause/point-deduction/venue-altitude/training-camp/weapon-timing/judge-score annotations']),indent=2))
    protocol=dict(created_at=now.isoformat(),primary_population='All original eligible decisive target fights, including 0/1-prior-UFC-fight athletes; no experience filter in training or primary evaluation.',target_rows=len(d),history_fights=len(f),candidate_sets=specs,comparison='Prespecified families, same C=1 logistic; fixed C=0.1 all-family sensitivity.',nested_policy='At each year, choose candidate with lowest log loss in prior-year out-of-fold predictions, across all fights; never choose using current-year outcomes.',cutoff='October 10 omitted from reconstructed evaluation, included only in final fits.',dates='Annual forward folds 2017-2026; report development 2019-2024, previously seen 2025-2026 separately.',data_sha256=hashlib.sha256((dest/'matchup_features.parquet').read_bytes()).hexdigest(),limitations=['Older supplementary fights are historical inputs; the previously agreed target window remains unchanged.','Historical outcomes have already been inspected; 2025-2026 is not a fresh holdout.','Multiple family comparisons are exploratory; no profitability claim or automatic replacement of the user-selected model.','Past late-round features are survivor-conditioned and not a causal fatigue measure.','No current-fight outcomes or round counts enter that fight prediction.'])
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2));frames=[];folds=[];previous={};priors={name:[] for name in specs};selections=[]
    for year in range(2017,2027):
        train=d[d.event_date<pd.Timestamp(year,1,1)];test=d[d.event_date.dt.year.eq(year)&d.event_date.lt('2026-10-10')]
        if test.empty:continue
        assert train.event_date.max()<test.event_date.min()
        current={}
        for name,cols in specs.items():
            model=SymmetricCandidate('symmetric_regularized' if name.endswith('regularized') else 'symmetric_baseline').fit(train[cols],train.target);p=model.probability(test[cols]);assert np.allclose(p+model.probability(-test[cols]),1)
            g=test[['fight_id','event_id','event_date','target','a_pre_observed_fights','b_pre_observed_fights']].copy();g['candidate']=name;g['probability']=p;g['calibrated_probability']=np.nan;g['calibration_end']=None;g['train_end']=str(train.event_date.max().date());g['test_year']=year
            if priors[name]:
                prior=pd.concat(priors[name]);cal=OddCalibrator().fit(prior.probability,prior.target);g['calibrated_probability']=cal.predict(p);g['calibration_end']=str(prior.event_date.max().date())
            current[name]=g;priors[name].append(g.copy());frames.append(g);folds.append(dict(candidate=name,test_year=year,n_features=len(cols),**metrics(test.target,p)))
        if previous:
            losses={name:metrics(g.target,g.probability)['log_loss'] for name,g in previous.items()};chosen=min(losses,key=lambda n:(losses[n],n));g=current[chosen].copy();g['candidate']='prior_year_selected';g['selected_candidate']=chosen;g['selection_end']=str(previous[chosen].event_date.max().date());frames.append(g);selections.append(dict(test_year=year,selected_candidate=chosen,selection_end=g.selection_end.iloc[0],prior_year_losses=losses))
        previous=current;print('All-fight research fold complete:',year,flush=True)
    pred=pd.concat(frames,ignore_index=True);pred.to_csv(out/'all_oof_predictions.csv',index=False);eval_pred=pred[pred.test_year.ge(2019)].copy();ref=eval_pred[eval_pred.candidate.eq('main_pooled_57')][['fight_id','probability']].rename(columns={'probability':'baseline_probability'});eval_pred=eval_pred.merge(ref,on='fight_id',validate='many_to_one');summary=[]
    for name,g in eval_pred.groupby('candidate'):
        for period,mask in [('development_2019_2024',g.test_year.le(2024)),('previously_seen_2025_2026',g.test_year.ge(2025)),('all_evaluated_2019_2026',pd.Series(True,index=g.index))]:
            sub=g[mask];both=sub.a_pre_observed_fights.ge(2)&sub.b_pre_observed_fights.ge(2)
            for population,keep in [('all',pd.Series(True,index=sub.index)),('rookie_matchup',~both),('both_two_prior',both)]:
                h=sub[keep];m=metrics(h.target,h.probability);b=metrics(h.target,h.baseline_probability);summary.append(dict(candidate=name,period=period,population=population,**m,calibrated_log_loss=metrics(h.target,h.calibrated_probability)['log_loss'],accuracy_change=m['accuracy']-b['accuracy'],log_loss_gain=b['log_loss']-m['log_loss'],**event_bootstrap(h,h.baseline_probability.to_numpy(),draws=5000)))
    pd.DataFrame(summary).to_csv(out/'model_comparison.csv',index=False);pd.DataFrame(folds).to_csv(out/'folds.csv',index=False);eval_pred.to_csv(out/'evaluation_predictions.csv',index=False);(out/'prior_year_selections.json').write_text(json.dumps(selections,indent=2))
    for name,cols in specs.items():
        model=SymmetricCandidate('symmetric_regularized' if name.endswith('regularized') else 'symmetric_baseline').fit(d[cols],d.target);oof=eval_pred[eval_pred.candidate.eq(name)];cal=OddCalibrator().fit(oof.probability,oof.target);joblib.dump(dict(model=model,calibrator=cal,feature_columns=cols,train_end=str(d.event_date.max().date()),training_rows=len(d),status='all_population_research_not_promoted',input_sha256=protocol['data_sha256']),out/(name+'.joblib'))
    (REPORT_DIR/'all_fight_research_latest.json').write_text(json.dumps(dict(report_directory=str(out.relative_to(REPORT_DIR)),status='complete_not_promoted'),indent=2));print(pd.DataFrame(summary).query("period=='development_2019_2024' and population=='all'")[['candidate','n','accuracy','log_loss','log_loss_gain']].sort_values('log_loss').to_string(index=False));print('SAVED',out)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
