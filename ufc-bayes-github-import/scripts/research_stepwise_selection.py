"""Training-only forward AIC/BIC and backward Wald/IC selection; forward evaluation."""
import sys,json,hashlib,time
from pathlib import Path
from datetime import datetime,timezone
import joblib,numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ufc_predictor.config import DATA_DIR,REPORT_DIR
from ufc_predictor.evaluation.stepwise import StepwiseLogit
from ufc_predictor.evaluation.research import SymmetricCandidate,metrics,event_bootstrap


def run_selection(train,features,folder,label):
    path=folder/(label+'_selection.json')
    if path.exists():return json.loads(path.read_text())
    start=time.monotonic();selector=StepwiseLogit(train[features],train.target);print(label,'start:',len(train),'training rows,',len(features),'candidates,',len(selector.names),'identifiable',flush=True)
    result,traces=selector.select();payload=dict(train_end=str(train.event_date.max().date()),n_train=len(train),results=result,traces=traces,elapsed_seconds=time.monotonic()-start);path.write_text(json.dumps(payload,indent=2));print(label,'selected:',{n:len(r['features']) for n,r in result.items()},'seconds',round(payload['elapsed_seconds'],1),flush=True);return payload

def main():
    source=DATA_DIR/'notebook/selection';d=pd.read_parquet(source/'matchup_features.parquet');d.event_date=pd.to_datetime(d.event_date);config=json.loads((source/'feature_columns.json').read_text());features=config['candidate_features'];main_features=config['main_features'];now=datetime.now(timezone.utc);out=REPORT_DIR/'stepwise_selection'/now.strftime('%Y%m%dT%H%M%S%fZ');out.mkdir(parents=True)
    protocol=dict(created_at=now.isoformat(),candidate_features=features,selection_likelihood='Unpenalized binomial logit with a fitted intercept; AIC=-2 LL+2 k and BIC=-2 LL+log(n) k, k includes intercept. Zero imputation and scale learned on training rows only.',forward='Start intercept-only; refit every one-feature addition; add largest likelihood gain if criterion decreases. AIC/BIC share rankings at equal model dimension but have separate stop points.',backward='Start full identifiable span; refit after dropping the largest two-sided Wald p-value; separate AIC/BIC stop at first non-improving deletion.',rank_handling='Training-only centered pivoted QR removes constant and exact linear dependencies; no arbitrary p-value for unidentifiable coefficients.',evaluation='Reselect using training rows strictly earlier than each test year, then refit the existing C=1 symmetric estimator on the selected subset. Selection likelihood differs from deployed constrained/regularized likelihood; IC is a screening criterion, not the penalized model AIC.',years=list(range(2019,2025)),selection_for_final_lists='Training through 2024 only. 2025-2026 previously-seen comparison uses these frozen feature lists.',final_model_fitting='All original 6230 target labels through October 10, after evaluation; no selection based on latest card.',limitations=['Outcome labels have already been inspected in this project; no fresh untouched holdout.','Stepwise paths can be unstable and local optima; correlated features may substitute for each other.','Wald p-values are model-based, unadjusted for repeated fighters/events and post-selection; not confirmatory significance tests.','IC criteria and comparisons consume development data; no causal or profitability claim.','Only supported historical features; no invented weight-cut/foul/altitude/weapon timing annotations.'],input_sha256=hashlib.sha256((source/'matchup_features.parquet').read_bytes()).hexdigest())
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2));(REPORT_DIR/'stepwise_selection_running.json').write_text(json.dumps(dict(report_directory=str(out.relative_to(REPORT_DIR))),indent=2))
    frames=[];folds=[];stability=[]
    # Final development lists are selected first; they never choose later-year
    # evaluation fits or leak into the nested development fold selections.
    final=run_selection(d[d.event_date.lt('2025-01-01')],features,out,'development_through_2024');final_sets={n:r['features'] for n,r in final['results'].items()}
    for year in range(2019,2027):
        train=d[d.event_date<pd.Timestamp(year,1,1)];test=d[d.event_date.dt.year.eq(year)&d.event_date.lt('2026-10-10')]
        if test.empty:continue
        if year<=2024:
            selected=run_selection(train,features,out,'nested_'+str(year));sets={n:r['features'] for n,r in selected['results'].items()}
        else:sets=final_sets
        for name,cols in {'main_pooled_57':main_features,**sets}.items():
            if not cols:p=np.full(len(test),.5)
            else:p=SymmetricCandidate('symmetric_baseline').fit(train[cols],train.target).probability(test[cols])
            g=test[['fight_id','event_id','event_date','target','a_pre_observed_fights','b_pre_observed_fights']].copy();g['probability']=p;g['candidate']=name;g['test_year']=year;g['train_end']=str(train.event_date.max().date());g['selection_end']=str(train.event_date.max().date()) if year<=2024 else final['train_end'];frames.append(g)
            folds.append(dict(candidate=name,test_year=year,n_features=len(cols),**metrics(test.target,p)))
            if year<=2024 and name!='main_pooled_57':stability.extend(dict(test_year=year,candidate=name,feature=c) for c in cols)
        print('Stepwise chronological evaluation complete:',year,flush=True)
    pred=pd.concat(frames,ignore_index=True);ref=pred[pred.candidate.eq('main_pooled_57')][['fight_id','probability']].rename(columns={'probability':'baseline_probability'});pred=pred.merge(ref,on='fight_id',validate='many_to_one');summary=[]
    for name,g in pred.groupby('candidate'):
        for period,mask in [('nested_development_2019_2024',g.test_year.le(2024)),('previously_seen_2025_2026',g.test_year.ge(2025))]:
            sub=g[mask];both=sub.a_pre_observed_fights.ge(2)&sub.b_pre_observed_fights.ge(2)
            for population,keep in [('all',pd.Series(True,index=sub.index)),('both_two_prior',both)]:
                h=sub[keep];m=metrics(h.target,h.probability);b=metrics(h.target,h.baseline_probability);summary.append(dict(candidate=name,period=period,population=population,**m,accuracy_change=m['accuracy']-b['accuracy'],log_loss_gain=b['log_loss']-m['log_loss'],**event_bootstrap(h,h.baseline_probability.to_numpy(),draws=5000)))
    pred.to_csv(out/'chronological_predictions.csv',index=False);pd.DataFrame(summary).to_csv(out/'model_comparison.csv',index=False);pd.DataFrame(folds).to_csv(out/'folds.csv',index=False);pd.DataFrame(stability).to_csv(out/'selection_stability.csv',index=False)
    rows=[]
    for name,cols in final_sets.items():
        r=final['results'][name];rows.append(dict(candidate=name,n_features=len(cols),**{k:r[k] for k in ['aic','bic','log_likelihood','gradient_max']},features=json.dumps(cols)))
        model=SymmetricCandidate('symmetric_baseline').fit(d[cols],d.target) if cols else None
        joblib.dump(dict(model=model,feature_columns=cols,train_end=str(d.event_date.max().date()),selection_end=final['train_end'],status='stepwise_research_not_promoted',input_sha256=protocol['input_sha256']),out/(name+'.joblib'))
    pd.DataFrame(rows).to_csv(out/'final_selected_sets.csv',index=False)
    (REPORT_DIR/'stepwise_selection_latest.json').write_text(json.dumps(dict(report_directory=str(out.relative_to(REPORT_DIR)),status='complete_not_promoted'),indent=2));print(pd.DataFrame(summary).query("period=='nested_development_2019_2024' and population=='both_two_prior'")[['candidate','n','accuracy','log_loss','log_loss_gain']].to_string(index=False));print('SAVED',out);(REPORT_DIR/'stepwise_selection_running.json').unlink(missing_ok=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
