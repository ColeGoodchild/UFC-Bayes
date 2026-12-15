"""Rebuild every supported odd prior-fight feature family from accepted round data."""
import json,sys,hashlib
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ufc_predictor.config import DATA_DIR,PROCESSED_DIR
from ufc_predictor.features.asof import build_snapshots,build_matchups,STAT_KEYS
from ufc_predictor.features.records import build_record_snapshots,add_record_percentages
from ufc_predictor.features.round_history import add_round_features
from ufc_predictor.features.detailed_round_history import add_detailed_features
from ufc_predictor.features.opponent_adjusted import build_opponent_adjusted,add_adjusted_differences
from ufc_predictor.features.signal_research import add_signal_features

def main():
    folder=DATA_DIR/'notebook/detailed_rounds';f=pd.read_parquet(folder/'fight_history_full.parquet');f.event_date=pd.to_datetime(f.event_date);f.loc[f.method.str.startswith('TKO',na=False),'method']='KO/TKO';r=pd.read_parquet(folder/'fighter_rounds_full.parquet')
    totals=r.groupby(['fight_id','fighter_id'])[STAT_KEYS].agg(lambda x:x.sum(min_count=len(x))).reset_index();pairs=pd.concat([f[['fight_id','fighter_a_id']].rename(columns={'fighter_a_id':'fighter_id'}),f[['fight_id','fighter_b_id']].rename(columns={'fighter_b_id':'fighter_id'})]);totals=pairs.merge(totals,on=['fight_id','fighter_id'],how='left',validate='one_to_one')
    d=build_matchups(f,build_snapshots(f,totals));targets=pd.read_parquet(folder/'matchup_features.parquet');d=d.set_index('fight_id').loc[targets.fight_id].reset_index();assert np.array_equal(d.target,targets.target)
    attrs=pd.read_parquet(PROCESSED_DIR/'fighter_attributes.parquet');attr=attrs.set_index('fighter_id')
    for side in ['a','b']:
        d[side+'_age']=(d.event_date-pd.to_datetime(d['fighter_'+side+'_id'].map(attr.dob))).dt.days/365.2425
        d[side+'_prior_stat_coverage']=d[side+'_pre_stat_fights']/d[side+'_pre_observed_fights'].replace(0,np.nan)
        for c in ['height_inches','reach_inches','stance']:d[side+'_'+c]=d['fighter_'+side+'_id'].map(attr[c])
    for c in ['age','height_inches','reach_inches','prior_stat_coverage']:d['diff_'+c]=d['a_'+c]-d['b_'+c]
    for stance in ['Southpaw','Switch']:d['diff_'+stance.lower()]=d.a_stance.eq(stance).astype(float)-d.b_stance.eq(stance).astype(float)
    records=build_record_snapshots(f);fields=[c for c in records if c.startswith('pre_')]
    for side in ['a','b']:d=d.merge(records[['fight_id','fighter_id']+fields].rename(columns={'fighter_id':'fighter_'+side+'_id',**{c:side+'_'+c for c in fields}}),on=['fight_id','fighter_'+side+'_id'],validate='one_to_one')
    for c in fields:d['diff_'+c]=d['a_'+c]-d['b_'+c]
    d=add_record_percentages(d);d,old_round=add_round_features(d,f,r);d,detailed=add_detailed_features(d,f,r)
    # signal helper remaps attributes itself; remove earlier attribute fields
    # first to avoid ambiguity or retaining stale values.
    d=d.drop(columns=[side+'_'+c for side in ['a','b'] for c in ['height_inches','reach_inches','stance']]);d,signal_groups=add_signal_features(d,f,totals,attrs)
    d=add_adjusted_differences(d,build_opponent_adjusted(f,totals))
    d['diff_age_squared']=(d.a_age**2-d.b_age**2)/100;d['diff_log_layoff']=np.log1p(d.a_pre_layoff_days.clip(lower=0))-np.log1p(d.b_pre_layoff_days.clip(lower=0));d['diff_log_experience']=np.log1p(d.a_pre_observed_fights)-np.log1p(d.b_pre_observed_fights)
    for c in ['diff_age','diff_pre_layoff_days','diff_pre_sig_str_per_min','diff_pre_td_per15']:d[c+'_rounds_interaction']=d[c]*(d.scheduled_rounds-3)
    features=[c for c in d if c.startswith(('diff_','round_prior_','detailed_prior_','signal_'))]
    dest=DATA_DIR/'notebook/selection';dest.mkdir(parents=True,exist_ok=True);d.to_parquet(dest/'matchup_features.parquet',index=False);d.to_csv(dest/'matchup_features.csv',index=False)
    cfg=json.loads((folder/'feature_columns.json').read_text());main_features=cfg['default_features']+cfg['breakdown_features']
    # The promoted model and its research matrix must agree on every input.
    a=d[main_features].to_numpy(float);b=targets[main_features].to_numpy(float);assert np.allclose(a,b,equal_nan=True), 'Main-model training/inference feature mismatch'
    config=dict(candidate_features=features,main_features=main_features,signal_groups=signal_groups,excluded_columns=[c for c in d if c not in features],target='target',strict_rule='All summaries use strictly earlier event dates; source/profile revisions are retrospective.',source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [folder/'fight_history_full.parquet',folder/'fighter_rounds_full.parquet',PROCESSED_DIR/'fighter_attributes.parquet']},scope_note='All supported odd historical feature families, not outcome metadata, separate A/B levels or unobserved weight-cut/foul/altitude annotations. Shrinkage strengths/model classes are estimator configurations rather than primitive candidate features.')
    (dest/'feature_columns.json').write_text(json.dumps(config,indent=2));print('Saved selection matrix',d.shape,'candidate features',len(features))
if __name__=='__main__':main()
