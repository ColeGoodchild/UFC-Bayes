"""Descriptive measurements enabled by round counts, with explicit causal limits."""
import json,sys
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ufc_predictor.config import DATA_DIR,REPORT_DIR

def main():
    source=DATA_DIR/'notebook/detailed_rounds';r=pd.read_parquet(source/'fighter_rounds_full.parquet');f=pd.read_parquet(source/'fight_history_full.parquet');f.event_date=pd.to_datetime(f.event_date);out=REPORT_DIR/'round_research_capabilities';out.mkdir(exist_ok=True)
    # Same fighter, sufficiently observed R1/R3; no assumption of exponential decay.
    a=r[r['round'].eq(1)&r.round_seconds.ge(240)];b=r[r['round'].eq(3)&r.round_seconds.ge(240)];pairs=a.merge(b,on=['fight_id','fighter_id'],suffixes=('_r1','_r3'),validate='one_to_one')
    pairs['attempt_rate_change']=pairs.sig_str_attempted_r3/(pairs.round_seconds_r3/60)-pairs.sig_str_attempted_r1/(pairs.round_seconds_r1/60)
    pairs['landed_rate_change']=pairs.sig_str_landed_r3/(pairs.round_seconds_r3/60)-pairs.sig_str_landed_r1/(pairs.round_seconds_r1/60)
    pairs[['fight_id','fighter_id','fighter_name_r1','weight_class_r1','attempt_rate_change','landed_rate_change']].to_csv(out/'paired_round1_round3.csv',index=False)
    # Per-round knockdown opportunities, not within-round knockdown timestamps.
    kd=r[r['round'].eq(1)&r.knockdowns.gt(0)].merge(f[['fight_id','fighter_a_id','fighter_b_id','winner','method']],on='fight_id',validate='many_to_one')
    kd['won']=(kd.fighter_id.eq(kd.fighter_a_id)&kd.winner.eq('A'))|(kd.fighter_id.eq(kd.fighter_b_id)&kd.winner.eq('B'));kd['finish_win']=kd.won&kd.method.str.match(r'^(KO|TKO|Submission)\b',case=False,na=False);kd['decision_win']=kd.won&kd.method.str.contains('Decision',case=False,na=False)
    kd[['fight_id','fighter_id','fighter_name','weight_class','knockdowns','won','finish_win','decision_win']].to_csv(out/'round1_knockdown_opportunities.csv',index=False)
    # First observed five-round appearance; exposure conditional on reaching R4/5.
    prior={};records=[]
    for date,group in f.sort_values(['event_date','fight_id']).groupby('event_date'):
        pending=[]
        for row in group.to_dict('records'):
            if row['scheduled_rounds']!=5:continue
            for fid in [row['fighter_a_id'],row['fighter_b_id']]:records.append(dict(fight_id=row['fight_id'],fighter_id=fid,first_observed_five_round=prior.get(fid,0)==0,prior_five_round_bouts=prior.get(fid,0)));pending.append(fid)
        for fid in pending:prior[fid]=prior.get(fid,0)+1
    five=pd.DataFrame(records);g=r.merge(five,on=['fight_id','fighter_id'],validate='many_to_one');g['phase']=np.where(g['round'].le(3),'rounds1_3','rounds4_5');agg=g.groupby(['fight_id','fighter_id','first_observed_five_round','phase'])[['sig_str_landed','sig_str_attempted','td_landed','td_attempted']].sum();agg['sig_accuracy']=agg.sig_str_landed/agg.sig_str_attempted.replace(0,np.nan);agg['td_accuracy']=agg.td_landed/agg.td_attempted.replace(0,np.nan);wide=agg[['sig_accuracy','td_accuracy']].unstack('phase');wide.columns=['_'.join(c) for c in wide.columns];wide=wide.dropna(subset=['sig_accuracy_rounds1_3','sig_accuracy_rounds4_5']).reset_index();wide['sig_accuracy_change']=wide.sig_accuracy_rounds4_5-wide.sig_accuracy_rounds1_3;wide.to_csv(out/'five_round_accuracy_changes.csv',index=False)
    summaries=wide.groupby('first_observed_five_round').agg(fighter_bouts=('fight_id','size'),mean_accuracy_change=('sig_accuracy_change','mean'),median_accuracy_change=('sig_accuracy_change','median')).reset_index();summaries.to_csv(out/'five_round_summary.csv',index=False)
    summary=dict(paired_r1_r3_fighter_bouts=len(pairs),paired_r1_r3_fights=pairs.fight_id.nunique(),mean_attempts_per_min_change=float(pairs.attempt_rate_change.mean()),median_attempts_per_min_change=float(pairs.attempt_rate_change.median()),r1_knockdown_fighter_opportunities=len(kd),r1_knockdown_distinct_bouts=kd.fight_id.nunique(),r1_knockdown_win_rate=float(kd.won.mean()),r1_knockdown_finish_win_rate=float(kd.finish_win.mean()),r1_knockdown_decision_win_rate=float(kd.decision_win.mean()),late_round_fighter_bouts=len(wide),five_round_summaries=summaries.to_dict('records'),limitations=['Unadjusted descriptions, not causal effects or model validation.','Knockdowns have round counts, not exact timestamps; early-versus-late within-round timing cannot be answered.','R1/R3 and R4/R5 samples condition on surviving to those rounds.','First observed five-round means within recorded UFC history; no prior non-UFC exposure.','No comprehensive weight-cut/short-notice/altitude/foul/point-deduction/visible-damage/judge-score annotations in this dataset.'])
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
