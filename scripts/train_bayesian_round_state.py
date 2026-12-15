"""Build and chronologically evaluate end-of-round Bayesian state updates."""
from __future__ import annotations
import json, hashlib
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from ufc_predictor.config import ROOT, DATA_DIR, REPORT_DIR, MODEL_DIR
from ufc_predictor.models.bayesian_bradley_terry import BayesianBradleyTerry
from ufc_predictor.models.bayesian_round_state import BayesianRoundEvidenceUpdater
from scripts.train_bayesian_model import BASE_FEATURES, load_dataset

STATE_FEATURES=["cum_sig_rate_diff","cum_sig_accuracy_diff","cum_td_rate_diff","cum_control_diff","cum_kd_rate_diff","cum_sub_rate_diff","cum_total_strike_rate_diff","round_sig_rate_diff","round_sig_accuracy_diff","round_td_rate_diff","round_control_diff","workload_change_diff"]
STAT_COLS=["knockdowns","sig_str_landed","sig_str_attempted","total_str_landed","total_str_attempted","td_landed","td_attempted","sub_attempts","control_seconds"]

def build_states(data, rounds, fights):
    rounds=rounds[rounds.fight_id.isin(set(data.fight_id)) & rounds.breakdown_valid.eq(True)].copy()
    if rounds.duplicated(["fight_id","fighter_id","round"]).any(): raise ValueError("Duplicate fighter-round records")
    fight_meta=fights.set_index("fight_id").to_dict("index")
    data_idx=data.set_index("fight_id")
    output=[]
    for fid,g in rounds.groupby("fight_id",sort=False):
        if fid not in data_idx.index or fid not in fight_meta: continue
        meta=fight_meta[fid]; base=data_idx.loc[fid]
        if meta["fighter_a_id"] != base.fighter_a_id or meta["fighter_b_id"] != base.fighter_b_id: continue
        by={(str(r.fighter_id),int(r.round)):r for r in g.itertuples(index=False)}
        a,b=str(meta["fighter_a_id"]),str(meta["fighter_b_id"])
        max_round=int(g["round"].max()); cum={a:dict.fromkeys(STAT_COLS,0.0)|{"seconds":0.0},b:dict.fromkeys(STAT_COLS,0.0)|{"seconds":0.0}}
        prev_rate={a:0.0,b:0.0}
        method=str(meta.get("method","")); is_decision=method.lower().startswith("decision")
        for rnd in range(1,max_round+1):
            ra,rb=by.get((a,rnd)),by.get((b,rnd))
            if ra is None or rb is None: break
            if not is_decision and pd.notna(meta.get("finish_round")) and int(meta["finish_round"])<=rnd: break
            if not all(np.isfinite(getattr(x,"round_seconds")) and getattr(x,"round_seconds")>0 for x in (ra,rb)): break
            if abs(float(ra.round_seconds)-float(rb.round_seconds))>1: break
            seconds=float(ra.round_seconds)
            current={a:ra,b:rb}
            for fighter,row in current.items():
                for col in STAT_COLS:
                    value=getattr(row,col)
                    if pd.notna(value): cum[fighter][col]+=float(value)
                cum[fighter]["seconds"]+=seconds
            def rate(f,stat,scale=1.0): return scale*cum[f][stat]/max(cum[f]["seconds"],1.0)
            def current_rate(f,stat,scale=1.0): return scale*float(getattr(current[f],stat) or 0)/seconds
            def accuracy(f):
                row=cum[f]; return (row["sig_str_landed"]+1)/(row["sig_str_attempted"]+2)
            def control(f): return cum[f]["control_seconds"]/max(cum[f]["seconds"],1.0)
            def current_control(f): return float(getattr(current[f],"control_seconds") or 0)/seconds
            f={
              "cum_sig_rate_diff":rate(a,"sig_str_landed",300)-rate(b,"sig_str_landed",300),
              "cum_sig_accuracy_diff":accuracy(a)-accuracy(b),
              "cum_td_rate_diff":rate(a,"td_landed",900)-rate(b,"td_landed",900),
              "cum_control_diff":control(a)-control(b),
              "cum_kd_rate_diff":rate(a,"knockdowns",900)-rate(b,"knockdowns",900),
              "cum_sub_rate_diff":rate(a,"sub_attempts",900)-rate(b,"sub_attempts",900),
              "cum_total_strike_rate_diff":rate(a,"total_str_landed",300)-rate(b,"total_str_landed",300),
              "round_sig_rate_diff":current_rate(a,"sig_str_landed",300)-current_rate(b,"sig_str_landed",300),
              "round_sig_accuracy_diff":(float(ra.sig_str_landed or 0)+1)/(float(ra.sig_str_attempted or 0)+2)-(float(rb.sig_str_landed or 0)+1)/(float(rb.sig_str_attempted or 0)+2),
              "round_td_rate_diff":current_rate(a,"td_landed",900)-current_rate(b,"td_landed",900),
              "round_control_diff":current_control(a)-current_control(b),
              "workload_change_diff":(current_rate(a,"sig_str_attempted",300)-prev_rate[a])-(current_rate(b,"sig_str_attempted",300)-prev_rate[b]),
            }
            output.append({"fight_id":fid,"round":rnd,"event_id":base.event_id,"event_date":base.event_date,"fighter_a_id":a,"fighter_b_id":b,"target":int(base.target),**f})
            prev_rate={a:current_rate(a,"sig_str_attempted",300),b:current_rate(b,"sig_str_attempted",300)}
    return pd.DataFrame(output)

def metrics(y,p):
    p=np.clip(np.asarray(p,float),1e-6,1-1e-6); y=np.asarray(y,int)
    return {"n":len(y),"accuracy":float(accuracy_score(y,p>=.5)),"log_loss":float(log_loss(y,p,labels=[0,1])),"brier":float(brier_score_loss(y,p)),"auc":float(roc_auc_score(y,p)) if len(np.unique(y))>1 else None}

def main():
    data=load_dataset(); rounds=pd.read_csv(DATA_DIR/"notebook/detailed_rounds/fighter_rounds_full.csv",low_memory=False); fights=pd.read_csv(DATA_DIR/"notebook/fights.csv",low_memory=False)
    states=build_states(data,rounds,fights)
    if states.empty: raise RuntimeError("No eligible end-of-round states")
    fold_preds=[]; summaries=[]
    for year in range(2019,2025):
        train=data[data.event_date<pd.Timestamp(year,1,1)].copy(); test=data[(data.event_date>=pd.Timestamp(year,1,1))&(data.event_date<pd.Timestamp(year+1,1,1))].copy()
        if train.empty or test.empty: continue
        prior=BayesianBradleyTerry(BASE_FEATURES,fighter_ability_prior_sd=.10).fit(train)
        train_prior=prior.predict_posterior(train).probability_a.to_numpy(); test_prior=prior.predict_posterior(test).probability_a.to_numpy()
        train_map=dict(zip(train.fight_id,train_prior)); test_map=dict(zip(test.fight_id,test_prior))
        tr=states[states.fight_id.isin(set(train.fight_id))].copy(); te=states[states.fight_id.isin(set(test.fight_id))].copy()
        tr["prior_probability_a"]=tr.fight_id.map(train_map); te["prior_probability_a"]=te.fight_id.map(test_map)
        for rnd in sorted(set(tr["round"])&set(te["round"])):
            trr=tr[tr["round"]==rnd].dropna(subset=STATE_FEATURES+["prior_probability_a"]); ter=te[te["round"]==rnd].dropna(subset=STATE_FEATURES+["prior_probability_a"])
            if len(trr)<100 or len(ter)<20 or trr.target.nunique()<2: continue
            updater=BayesianRoundEvidenceUpdater(STATE_FEATURES).fit(trr)
            pred=updater.predict(ter); m=metrics(ter.target,pred["probability_a"])
            baseline=metrics(ter.target,pred["survival_conditioned_prior_probability_a"])
            raw_baseline=metrics(ter.target,ter.prior_probability_a)
            summaries.append({"year":year,"round":int(rnd),"model":"bayesian_round_evidence","baseline_model":"pre_fight_bayesian_prior","n_train":len(trr),**m,"baseline_log_loss":baseline["log_loss"],"baseline_brier":baseline["brier"],"raw_prior_log_loss":raw_baseline["log_loss"],"raw_prior_brier":raw_baseline["brier"],"log_loss_gain":baseline["log_loss"]-m["log_loss"],"brier_gain":baseline["brier"]-m["brier"]})
            out=ter[["fight_id","event_id","event_date","fighter_a_id","fighter_b_id","target","round","prior_probability_a"]].copy(); out["updated_probability_a"]=pred["probability_a"]; out["survival_conditioned_prior_a"]=pred["survival_conditioned_prior_probability_a"]; out["log_bayes_factor"]=pred["log_bayes_factor"]; out["year"]=year; fold_preds.append(out)
        print(f"{year}: states train={len(tr):,}, test={len(te):,}",flush=True)
    REPORT_DIR.mkdir(exist_ok=True,parents=True); MODEL_DIR.mkdir(exist_ok=True,parents=True)
    pred=pd.concat(fold_preds,ignore_index=True); summary=pd.DataFrame(summaries)
    pred.to_csv(REPORT_DIR/"bayesian_round_state_predictions.csv",index=False); summary.to_csv(REPORT_DIR/"bayesian_round_state_folds.csv",index=False)
    aggregate=[]
    for rnd,g in pred.groupby("round"):
        s=summary[summary["round"]==rnd]
        aggregate.append({"round":int(rnd),**metrics(g.target,g.updated_probability_a),"baseline_log_loss":float(s.baseline_log_loss.mean()),"baseline_brier":float(s.baseline_brier.mean()),"raw_prior_log_loss":float(s.raw_prior_log_loss.mean()),"raw_prior_brier":float(s.raw_prior_brier.mean()),"mean_fold_log_loss_gain":float(s.log_loss_gain.mean()),"mean_fold_brier_gain":float(s.brier_gain.mean())})
    pd.DataFrame(aggregate).to_csv(REPORT_DIR/"bayesian_round_state_summary.csv",index=False)
    # Deployable state updaters are fit on all available state records, paired with the existing pre-fight model.
    pre=joblib.load(MODEL_DIR/"bayesian_bradley_terry.joblib"); states["prior_probability_a"]=pre.predict_posterior(data.set_index("fight_id").loc[states.fight_id].reset_index()).probability_a.to_numpy()
    deployed={}
    for rnd,g in states.groupby("round"):
        if len(g)>=100 and g.target.nunique()==2: deployed[int(rnd)]=BayesianRoundEvidenceUpdater(STATE_FEATURES).fit(g)
    artifact={"model":"bayesian_end_of_round_evidence_updates","round_updaters":deployed,"state_features":STATE_FEATURES,"round_resolution":"completed_round_only","data_cutoff":str(data.event_date.max().date()),"training_state_rows":len(states),"limitations":["Round aggregates do not support second-by-second updates.","Late-round training populations are conditioned on surviving to that round.","Historical source observations are retrospective, not historically timestamp-attested.","Gaussian evidence likelihood is a working approximation; no exact MCMC posterior."]}
    path=MODEL_DIR/"bayesian_round_state.joblib"; joblib.dump(artifact,path)
    meta={k:v for k,v in artifact.items() if k!="round_updaters"}; meta["sha256"]=hashlib.sha256(path.read_bytes()).hexdigest(); (REPORT_DIR/"bayesian_round_state_model.json").write_text(json.dumps(meta,indent=2))
    print(pd.DataFrame(aggregate).to_string(index=False)); print(f"Saved {path}")
if __name__=="__main__": main()
