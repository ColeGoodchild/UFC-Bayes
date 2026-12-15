"""Strict pre-2025 development / 2025+ holdout validation for round-state models.

Compares the original Phase 2 feature set with an expanded round-transition set.
Calibration maps are learned only from annual walk-forward OOF predictions (2019-24).
The 2025+ period is untouched until final evaluation.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from ufc_predictor.config import DATA_DIR, REPORT_DIR
from scripts.train_bayesian_model import load_dataset, BASE_FEATURES
from scripts.train_bayesian_round_state import STATE_FEATURES, STAT_COLS
from ufc_predictor.models.bayesian_bradley_terry import BayesianBradleyTerry
from ufc_predictor.models.bayesian_round_state import BayesianRoundEvidenceUpdater

V2_FEATURES = STATE_FEATURES + [
    "round_sig_attempt_rate_change_diff", "round_sig_landed_rate_change_diff",
    "round_td_attempt_rate_change_diff", "round_total_strike_rate_change_diff",
    "round_control_change_diff", "round_sig_accuracy_change_diff",
    "sig_attempt_retention_diff", "sig_landed_retention_diff",
    "td_attempt_retention_diff",
]


def build_states_v2(data: pd.DataFrame, rounds: pd.DataFrame, fights: pd.DataFrame) -> pd.DataFrame:
    rounds = rounds[rounds.fight_id.isin(set(data.fight_id)) & rounds.breakdown_valid.eq(True)].copy()
    if rounds.duplicated(["fight_id", "fighter_id", "round"]).any():
        raise ValueError("Duplicate fighter-round records")
    fight_meta = fights.set_index("fight_id").to_dict("index")
    data_idx = data.set_index("fight_id")
    output = []
    for fid, g in rounds.groupby("fight_id", sort=False):
        if fid not in data_idx.index or fid not in fight_meta:
            continue
        meta, base = fight_meta[fid], data_idx.loc[fid]
        a, b = str(meta["fighter_a_id"]), str(meta["fighter_b_id"])
        if meta["fighter_a_id"] != base.fighter_a_id or meta["fighter_b_id"] != base.fighter_b_id:
            continue
        by = {(str(r.fighter_id), int(r.round)): r for r in g.itertuples(index=False)}
        max_round = int(g["round"].max())
        cum = {f: dict.fromkeys(STAT_COLS, 0.0) | {"seconds": 0.0} for f in (a, b)}
        prev, first = {f: None for f in (a, b)}, {f: None for f in (a, b)}
        method = str(meta.get("method", "")); is_decision = method.lower().startswith("decision")
        for rnd in range(1, max_round + 1):
            ra, rb = by.get((a, rnd)), by.get((b, rnd))
            if ra is None or rb is None:
                break
            # A round containing the finish is not a completed-round observation.
            if not is_decision and pd.notna(meta.get("finish_round")) and int(meta["finish_round"]) <= rnd:
                break
            if not all(np.isfinite(getattr(x, "round_seconds")) and getattr(x, "round_seconds") > 0 for x in (ra, rb)):
                break
            if abs(float(ra.round_seconds) - float(rb.round_seconds)) > 1:
                break
            seconds = float(ra.round_seconds); current = {a: ra, b: rb}
            for fighter, row in current.items():
                for col in STAT_COLS:
                    value = getattr(row, col)
                    if pd.notna(value): cum[fighter][col] += float(value)
                cum[fighter]["seconds"] += seconds
            def rate(f, stat, scale=1.0): return scale * cum[f][stat] / max(cum[f]["seconds"], 1.0)
            def current_rate(f, stat, scale=1.0): return scale * float(getattr(current[f], stat) or 0) / seconds
            def accuracy(f, row=None):
                if row is None:
                    q = cum[f]; return (q["sig_str_landed"] + 1) / (q["sig_str_attempted"] + 2)
                return (float(row.sig_str_landed or 0) + 1) / (float(row.sig_str_attempted or 0) + 2)
            def control(f): return cum[f]["control_seconds"] / max(cum[f]["seconds"], 1.0)
            def current_control(f): return float(getattr(current[f], "control_seconds") or 0) / seconds
            # Per-fighter current-round rates, used to compute temporal deltas.
            now = {}
            for f in (a, b):
                now[f] = {
                    "sig_attempt": current_rate(f, "sig_str_attempted", 300),
                    "sig_landed": current_rate(f, "sig_str_landed", 300),
                    "td_attempt": current_rate(f, "td_attempted", 900),
                    "total_landed": current_rate(f, "total_str_landed", 300),
                    "control": current_control(f),
                    "accuracy": accuracy(f, current[f]),
                }
            def delta(key):
                if rnd == 1: return 0.0
                return (now[a][key] - prev[a][key]) - (now[b][key] - prev[b][key])
            def retention(key):
                if rnd == 1: return 0.0
                return ((now[a][key] + 0.25) / (first[a][key] + 0.25)) - ((now[b][key] + 0.25) / (first[b][key] + 0.25))
            f = {
                "cum_sig_rate_diff": rate(a, "sig_str_landed", 300) - rate(b, "sig_str_landed", 300),
                "cum_sig_accuracy_diff": accuracy(a) - accuracy(b),
                "cum_td_rate_diff": rate(a, "td_landed", 900) - rate(b, "td_landed", 900),
                "cum_control_diff": control(a) - control(b),
                "cum_kd_rate_diff": rate(a, "knockdowns", 900) - rate(b, "knockdowns", 900),
                "cum_sub_rate_diff": rate(a, "sub_attempts", 900) - rate(b, "sub_attempts", 900),
                "cum_total_strike_rate_diff": rate(a, "total_str_landed", 300) - rate(b, "total_str_landed", 300),
                "round_sig_rate_diff": now[a]["sig_landed"] - now[b]["sig_landed"],
                "round_sig_accuracy_diff": now[a]["accuracy"] - now[b]["accuracy"],
                "round_td_rate_diff": current_rate(a, "td_landed", 900) - current_rate(b, "td_landed", 900),
                "round_control_diff": now[a]["control"] - now[b]["control"],
                "workload_change_diff": (now[a]["sig_attempt"] - (prev[a]["sig_attempt"] if prev[a] else 0.0)) - (now[b]["sig_attempt"] - (prev[b]["sig_attempt"] if prev[b] else 0.0)),
                "round_sig_attempt_rate_change_diff": delta("sig_attempt"),
                "round_sig_landed_rate_change_diff": delta("sig_landed"),
                "round_td_attempt_rate_change_diff": delta("td_attempt"),
                "round_total_strike_rate_change_diff": delta("total_landed"),
                "round_control_change_diff": delta("control"),
                "round_sig_accuracy_change_diff": delta("accuracy"),
                "sig_attempt_retention_diff": retention("sig_attempt"),
                "sig_landed_retention_diff": retention("sig_landed"),
                "td_attempt_retention_diff": retention("td_attempt"),
            }
            output.append({"fight_id": fid, "round": rnd, "event_id": base.event_id,
                           "event_date": base.event_date, "fighter_a_id": a, "fighter_b_id": b,
                           "target": int(base.target), **f})
            if rnd == 1: first = {f: now[f].copy() for f in (a, b)}
            prev = {f: now[f].copy() for f in (a, b)}
    return pd.DataFrame(output)


def metrics(y, p):
    y = np.asarray(y, int); p = np.clip(np.asarray(p, float), 1e-7, 1-1e-7)
    return {"n": len(y), "accuracy": float(accuracy_score(y, p >= .5)),
            "log_loss": float(log_loss(y, p, labels=[0, 1])),
            "brier": float(brier_score_loss(y, p)),
            "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else None}


def ece(y, p, bins=10):
    y = np.asarray(y); p = np.asarray(p); out = 0.0; edges = np.linspace(0, 1, bins+1)
    for i in range(bins):
        m = (p >= edges[i]) & ((p < edges[i+1]) if i < bins-1 else (p <= edges[i+1]))
        if m.any(): out += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(out)


def fit_oof(data, states, features, tag):
    frames=[]
    for year in range(2019, 2025):
        train = data[data.event_date < pd.Timestamp(year,1,1)].copy()
        test = data[(data.event_date >= pd.Timestamp(year,1,1)) & (data.event_date < pd.Timestamp(year+1,1,1))].copy()
        if train.empty or test.empty: continue
        pre = BayesianBradleyTerry(BASE_FEATURES, fighter_ability_prior_sd=.10).fit(train)
        train_p = dict(zip(train.fight_id, pre.predict_posterior(train).probability_a))
        test_p = dict(zip(test.fight_id, pre.predict_posterior(test).probability_a))
        tr=states[states.fight_id.isin(set(train.fight_id))].copy(); te=states[states.fight_id.isin(set(test.fight_id))].copy()
        tr["prior_probability_a"] = tr.fight_id.map(train_p); te["prior_probability_a"] = te.fight_id.map(test_p)
        for rnd in sorted(set(tr["round"]) & set(te["round"])):
            a=tr[tr["round"]==rnd].dropna(subset=features+["prior_probability_a"])
            b=te[te["round"]==rnd].dropna(subset=features+["prior_probability_a"])
            if len(a)<100 or len(b)<20 or a.target.nunique()<2: continue
            updater=BayesianRoundEvidenceUpdater(features).fit(a); pred=updater.predict(b)
            out=b[["fight_id","event_id","event_date","target","round"]].copy()
            out["probability"] = pred["probability_a"]; out["prior"] = pred["survival_conditioned_prior_probability_a"]; out["year"] = year
            frames.append(out)
        print(f"{tag} OOF {year} complete", flush=True)
    return pd.concat(frames,ignore_index=True)


def holdout_eval(data, states, features, oof, tag):
    cutoff=pd.Timestamp("2025-01-01"); train=data[data.event_date<cutoff].copy(); test=data[data.event_date>=cutoff].copy()
    pre=BayesianBradleyTerry(BASE_FEATURES,fighter_ability_prior_sd=.10).fit(train)
    train_p=dict(zip(train.fight_id,pre.predict_posterior(train).probability_a)); test_p=dict(zip(test.fight_id,pre.predict_posterior(test).probability_a))
    tr=states[states.fight_id.isin(set(train.fight_id))].copy(); te=states[states.fight_id.isin(set(test.fight_id))].copy()
    tr["prior_probability_a"]=tr.fight_id.map(train_p); te["prior_probability_a"]=te.fight_id.map(test_p)
    outputs=[]; rows=[]; calibrators={}
    for rnd in sorted(set(tr["round"]) & set(te["round"])):
        a=tr[tr["round"]==rnd].dropna(subset=features+["prior_probability_a"])
        b=te[te["round"]==rnd].dropna(subset=features+["prior_probability_a"])
        d=oof[oof["round"]==rnd]
        if len(a)<100 or len(b)<20 or d.target.nunique()<2: continue
        updater=BayesianRoundEvidenceUpdater(features).fit(a); pred=updater.predict(b)
        raw=np.clip(pred["probability_a"],1e-7,1-1e-7); prior=np.asarray(pred["survival_conditioned_prior_probability_a"]); y=b.target.to_numpy()
        # Calibrate only rounds with a meaningful OOF sample; leave R4/R5 raw.
        if rnd <= 3 and len(d)>=300:
            z=logit(np.clip(d.probability.to_numpy(),1e-7,1-1e-7))
            # Mirror the calibration sample and fit with no intercept. This
            # preserves P(A|x) = 1 - P(B|-x), unlike unconstrained Platt scaling.
            z_mirrored=np.concatenate([z,-z])
            y_mirrored=np.concatenate([d.target.to_numpy(),1-d.target.to_numpy()])
            cal=LogisticRegression(C=1e6,fit_intercept=False,solver="lbfgs").fit(z_mirrored.reshape(-1,1),y_mirrored)
            calibrated=1.0/(1.0+np.exp(-cal.coef_[0,0]*logit(raw))); calibrators[int(rnd)]=cal
        else:
            cal=None; calibrated=raw.copy()
        mr,mc,mb=metrics(y,raw),metrics(y,calibrated),metrics(y,prior)
        rows.append({"model":tag,"round":int(rnd),"oof_calibration_n":len(d),"holdout_n":len(b),
          "raw_log_loss":mr["log_loss"],"calibrated_log_loss":mc["log_loss"],"baseline_log_loss":mb["log_loss"],
          "raw_brier":mr["brier"],"calibrated_brier":mc["brier"],"baseline_brier":mb["brier"],
          "raw_accuracy":mr["accuracy"],"calibrated_accuracy":mc["accuracy"],"raw_auc":mr["auc"],
          "calibration_ece_raw":ece(y,raw),"calibration_ece_calibrated":ece(y,calibrated),
          "platt_intercept":0.0 if cal else None,"platt_slope":float(cal.coef_[0,0]) if cal else None})
        out=b[["fight_id","event_id","event_date","target","round"]].copy(); out["probability_raw"]=raw; out["probability_calibrated"]=calibrated; out["probability_baseline"]=prior; out["model"]=tag; outputs.append(out)
    return pd.concat(outputs,ignore_index=True),pd.DataFrame(rows),calibrators


def main():
    data=load_dataset(); rounds=pd.read_csv(DATA_DIR/"notebook/detailed_rounds/fighter_rounds_full.csv",low_memory=False); fights=pd.read_csv(DATA_DIR/"notebook/fights.csv",low_memory=False)
    states=build_states_v2(data,rounds,fights)
    # Verify the state table is strictly fighter-A oriented and only contains completed rounds.
    if states.duplicated(["fight_id","round"]).any(): raise ValueError("Duplicate fight-round state")
    if not set(states.target.unique()).issubset({0,1}): raise ValueError("Invalid target")
    coverage=states.groupby(states.event_date.dt.year).fight_id.nunique().to_dict()
    audit={"target_fights":int(data.fight_id.nunique()),"fights_with_usable_state":int(states.fight_id.nunique()),
      "state_coverage_pct":float(100*states.fight_id.nunique()/data.fight_id.nunique()),
      "state_rows":len(states),"round_coverage_fights":{str(k):int(v) for k,v in states.groupby("round").fight_id.nunique().items()},
      "yearly_fights_with_state":{str(k):int(v) for k,v in coverage.items()},
      "round_source_rows_target":int(rounds.fight_id.isin(set(data.fight_id)).sum()),
      "round_source_direct_rows_target":int((rounds.fight_id.isin(set(data.fight_id)) & rounds.data_source.eq("direct_ufcstats")).sum()),
      "round_source_valid_rows_target":int((rounds.fight_id.isin(set(data.fight_id)) & rounds.breakdown_valid.eq(True)).sum()),
      "state_resolution":"completed round only; no intra-round timestamp inference"}
    # OOF predictions are generated using only earlier years and used only to fit calibrators.
    oof_v2=fit_oof(data,states,V2_FEATURES,"transition_v2")
    oof_v2.to_csv(REPORT_DIR/"bayesian_round_state_v2_oof_predictions.csv",index=False)
    # V1 existing OOF calibration sample is used for an apples-to-apples calibrated comparison.
    oof_v1=pd.read_csv(REPORT_DIR/"bayesian_round_state_predictions.csv").rename(columns={"updated_probability_a":"probability"})
    # Build V1 states from the same raw source by selecting its existing builder, then holdout-evaluate.
    from scripts.train_bayesian_round_state import build_states as build_states_v1
    states_v1=build_states_v1(data,rounds,fights)
    # Keep only shared audit and generate v1 holdout; no new OOF fitting required.
    v1_pred,v1_summary,_=holdout_eval(data,states_v1,STATE_FEATURES,oof_v1,"baseline_v1")
    v2_pred,v2_summary,_=holdout_eval(data,states,V2_FEATURES,oof_v2,"transition_v2")
    holdout=pd.concat([v1_pred,v2_pred],ignore_index=True)
    summary=pd.concat([v1_summary,v2_summary],ignore_index=True)
    # Paired event-cluster bootstrap, by model and round, calibrated-vs-survival baseline.
    rng=np.random.default_rng(42); boot=[]
    for (model,rnd),g in holdout.groupby(["model","round"]):
        y=g.target.to_numpy(); p=np.clip(g.probability_calibrated.to_numpy(),1e-7,1-1e-7); b=np.clip(g.probability_baseline.to_numpy(),1e-7,1-1e-7)
        ev=g.event_id.astype(str).to_numpy(); unique=np.unique(ev); groups={e:np.flatnonzero(ev==e) for e in unique}
        lp=-(y*np.log(p)+(1-y)*np.log(1-p)); lb=-(y*np.log(b)+(1-y)*np.log(1-b)); diffs=[]
        for _ in range(2000):
            idx=np.concatenate([groups[e] for e in rng.choice(unique,len(unique),replace=True)])
            diffs.append(float(np.mean(lb[idx]-lp[idx])))
        boot.append({"model":model,"round":int(rnd),"n":len(g),"log_loss_gain_vs_baseline":float(np.mean(lb-lp)),
          "ci_low":float(np.quantile(diffs,.025)),"ci_high":float(np.quantile(diffs,.975)),"bootstrap_unit":"event","replicates":2000})
    # Descriptive robustness by method and weight class for V2; suppress tiny groups.
    meta=fights[["fight_id","method","weight_class","scheduled_rounds"]].copy()
    meta["method_group"]=np.where(meta.method.str.lower().str.startswith("decision"),"decision","non-decision")
    v2=v2_pred.merge(meta,on="fight_id",how="left",validate="many_to_one")
    strata=[]
    for rnd,g0 in v2.groupby("round"):
        for key in ["method_group","weight_class"]:
            for name,g in g0.groupby(key,dropna=False):
                if len(g)<30: continue
                m=metrics(g.target,g.probability_calibrated)
                strata.append({"round":int(rnd),"stratifier":key,"group":str(name),**m})
    # Final report artifacts.
    REPORT_DIR.mkdir(parents=True,exist_ok=True)
    summary.to_csv(REPORT_DIR/"bayesian_round_state_validation_summary.csv",index=False)
    holdout.to_csv(REPORT_DIR/"bayesian_round_state_validation_holdout_predictions.csv",index=False)
    pd.DataFrame(boot).to_csv(REPORT_DIR/"bayesian_round_state_validation_bootstrap.csv",index=False)
    pd.DataFrame(strata).to_csv(REPORT_DIR/"bayesian_round_state_validation_strata.csv",index=False)
    (REPORT_DIR/"bayesian_round_state_validation_audit.json").write_text(json.dumps(audit,indent=2))
    print("AUDIT",json.dumps(audit,indent=2)); print("SUMMARY\n",summary.to_string(index=False)); print("BOOTSTRAP\n",pd.DataFrame(boot).to_string(index=False)); print("STRATA\n",pd.DataFrame(strata).to_string(index=False))

if __name__=="__main__": main()
