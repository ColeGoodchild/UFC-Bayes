"""Rebuild pre-fight inputs independently and reproduce both frozen model outputs."""
import hashlib,json,sys
from pathlib import Path
import joblib,numpy as np,pandas as pd,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ufc_predictor.config import DATA_DIR,PROCESSED_DIR,REPORT_DIR
from ufc_predictor.features.asof import build_snapshots,STAT_KEYS
from ufc_predictor.features.detailed_round_history import add_detailed_features
from ufc_predictor.features.bayesian_skills import build_skill_snapshots,add_skill_differences
from ufc_predictor.evaluation.neural import NeuralCandidate
from ufc_predictor.evaluation.lock_timing import validate_fight_day_lock


def main(card_id=None):
    torch.set_num_threads(1)
    marker={'card_id':card_id} if card_id else json.loads((REPORT_DIR/'dashboard_comparison_latest.json').read_text());folder=REPORT_DIR/'prospective'/marker['card_id']
    manifest=json.loads((folder/'prediction_manifest.json').read_text());comparison=json.loads((folder/'comparison.json').read_text());pred=pd.read_csv(folder/'card_predictions.csv');frozen=pd.read_csv(folder/'pre_fight_features.csv').set_index('provider_event_id').loc[pred.provider_event_id]
    assert hashlib.sha256(b''.join((folder/n).read_bytes() for n in ['card_predictions.csv','bookmaker_comparison.csv','prediction_manifest.json'])).hexdigest()==marker['card_id']
    assert hashlib.sha256((folder/'comparison.json').read_bytes()).hexdigest()==manifest['comparison_sha256']
    assert hashlib.sha256((folder/'pre_fight_features.csv').read_bytes()).hexdigest()==manifest['feature_inputs_sha256']
    validate_fight_day_lock(manifest,(folder/'official_card.html').read_text(),comparison['event_date'],comparison['locked_at'])
    day=pd.Timestamp(comparison['event_date']);source=DATA_DIR/'notebook/detailed_rounds'
    fights=pd.read_parquet(source/'fight_history_full.parquet');fights=fights[pd.to_datetime(fights.event_date)<day].copy()
    fights.loc[fights.method.str.startswith('TKO',na=False),'method']='KO/TKO'
    rounds=pd.read_parquet(source/'fighter_rounds_full.parquet');rounds=rounds[rounds.fight_id.isin(fights.fight_id)]
    stats=rounds.groupby(['fight_id','fighter_id'])[STAT_KEYS].agg(lambda x:x.sum(min_count=len(x))).reset_index()
    pairs=pd.concat([fights[['fight_id','fighter_a_id']].rename(columns={'fighter_a_id':'fighter_id'}),fights[['fight_id','fighter_b_id']].rename(columns={'fighter_b_id':'fighter_id'})]);stats=pairs.merge(stats,on=['fight_id','fighter_id'],how='left',validate='one_to_one')
    pending=pred.rename(columns={'fighter_home_id':'fighter_a_id','fighter_away_id':'fighter_b_id'}).copy();pending['fight_id']='query_'+pending.provider_event_id;pending['event_date']=comparison['event_date'];pending['winner']='no_contest';pending['method']=None;pending['duration_seconds']=np.nan
    empty=pd.DataFrame([dict(fight_id=r.fight_id,fighter_id=fid,**{k:np.nan for k in STAT_KEYS}) for r in pending.itertuples() for fid in [r.fighter_a_id,r.fighter_b_id]])
    combined=pd.concat([fights,pending],ignore_index=True)
    snapshots=build_snapshots(combined,pd.concat([stats,empty],ignore_index=True))
    detailed,_=add_detailed_features(pending[['fight_id']],combined,rounds);detailed=detailed.set_index('fight_id')
    attrs=pd.read_parquet(PROCESSED_DIR/'fighter_attributes.parquet').set_index('fighter_id');dob=pd.to_datetime(attrs.dob,errors='coerce')
    rebuilt=[]
    for r in pending.itertuples():
        h=snapshots[snapshots.fight_id.eq(r.fight_id)].set_index('fighter_id');a,b=h.loc[r.fighter_a_id],h.loc[r.fighter_b_id]
        x={c:a[c[5:]]-b[c[5:]] for c in manifest['neural_feature_columns'] if c.startswith('diff_pre_')}
        da,db=dob.get(r.fighter_a_id,pd.NaT),dob.get(r.fighter_b_id,pd.NaT)
        x['diff_age']=(db-da).days/365.2425 if pd.notna(da) and pd.notna(db) else np.nan
        x.update(detailed.loc[r.fight_id].to_dict());rebuilt.append(dict(provider_event_id=r.provider_event_id,**x))
    rebuilt=pd.DataFrame(rebuilt).set_index('provider_event_id')
    for col in manifest['neural_feature_columns']:
        assert np.allclose(rebuilt[col],frozen[col],equal_nan=True,atol=1e-10),col
    profile,_=build_skill_snapshots(combined,stats,prior_sd=.5)
    skills,cols=add_skill_differences(pending,profile,'skills_strong');skills=skills.set_index('provider_event_id')
    for col in cols:assert np.allclose(skills.loc[frozen.index,col],frozen[col],equal_nan=True,atol=1e-10),col
    blend=REPORT_DIR/json.loads((REPORT_DIR/'blend_skill_research_latest.json').read_text())['report_directory'];neural=REPORT_DIR/json.loads((REPORT_DIR/'neural_research_latest.json').read_text())['report_directory']
    lr_path=blend/'skills_strong_replace_rates.joblib';nn_path=neural/'nn_small_57.pt'
    for info,path in zip(comparison['models'],[lr_path,nn_path]):assert hashlib.sha256(path.read_bytes()).hexdigest()==info['model_sha256']
    lr=joblib.load(lr_path);nn=torch.load(nn_path,map_location='cpu',weights_only=False)
    p=lr['model'].probability(frozen[lr['feature_columns']]);pn=np.mean([NeuralCandidate.from_export(m).probability(frozen[nn['feature_columns']]) for m in nn['members']],axis=0)
    values=pd.DataFrame(comparison['fights']).set_index('provider_event_id').loc[frozen.index]
    assert np.allclose(p,values.p_logistic_home,atol=1e-12);assert np.allclose(pn,values.p_neural_home,atol=1e-7)
    audit=dict(card_id=marker['card_id'],status='passed',fights=len(pred),all_base_inputs_rebuilt=True,all_skill_inputs_rebuilt=True,both_model_probabilities_reproduced=True,locked_before_first_card_start=True,model_hashes_verified=True)
    (REPORT_DIR/'dashboard_comparison_audit.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit,indent=2))


if __name__=='__main__':main()
