"""Build CSVs with explicit pre-event feature roles and a safe feature allowlist."""
import json
import numpy as np
import pandas as pd
from ufc_predictor.config import PROCESSED_DIR,DATA_DIR,REPORT_DIR
from ufc_predictor.features.asof import build_snapshots,build_matchups
from ufc_predictor.features.records import build_record_snapshots,add_record_differences,add_record_percentages
from ufc_predictor.features.round_history import add_round_features


def main():
    dest=DATA_DIR/'notebook';f=pd.read_parquet(dest/'audited_fights.parquet')
    f['method_raw']=f.method
    f.loc[f.method.str.startswith('TKO',na=False),'method']='KO/TKO'
    stats=pd.read_parquet(dest/'fighter_fight_totals.parquet');rounds=pd.read_parquet(dest/'fighter_rounds.parquet')
    attrs=pd.read_parquet(PROCESSED_DIR/'fighter_attributes.parquet');names=pd.read_parquet(PROCESSED_DIR/'fighters.parquet').set_index('fighter_id').fighter_name
    audit=pd.read_parquet(dest/'fight_audit.parquet')
    if (audit.source_outcome_agrees.eq(False)&audit.outcome_review_status.isna()).any():raise ValueError('Resolve source outcome disagreements before exporting model labels')
    snapshots=build_snapshots(f,stats);d=build_matchups(f,snapshots);d.event_date=pd.to_datetime(d.event_date)
    d=add_record_percentages(add_record_differences(d,build_record_snapshots(f)))
    d,round_features=add_round_features(d,f,rounds)
    attrs=attrs.set_index('fighter_id')
    for side in ['a','b']:
        ids=d['fighter_'+side+'_id'];d['fighter_'+side+'_name']=ids.map(names)
        d[side+'_age']=(d.event_date-pd.to_datetime(ids.map(attrs.dob))).dt.days/365.2425
        for k in ['height_inches','reach_inches']:d[side+'_'+k]=ids.map(attrs[k])
        for stance in ['Southpaw','Switch']:
            values=ids.map(attrs.stance);d[side+'_'+stance.lower()]=values.eq(stance).astype(float).where(values.notna())
        d[side+'_rookie']=d[side+'_pre_observed_fights'].lt(2)
        d[side+'_prior_stat_coverage']=d[side+'_pre_stat_fights']/d[side+'_pre_observed_fights'].replace(0,np.nan)
    for k in ['age','height_inches','reach_inches','southpaw','switch','prior_stat_coverage']:d['diff_'+k]=d['a_'+k]-d['b_'+k]
    d['rookie_matchup']=d.a_rookie|d.b_rookie
    d['split']=np.select([d.event_date.lt('2019-01-01'),d.event_date.lt('2025-01-01')],['training_history','development_2019_2024'],default='previously_seen_2025_2026')
    d.loc[d.event_date.eq('2026-10-10'),'split']='latest_card_postevent_retraining_only'
    d['recommended_test_year']=d.event_date.dt.year.where(d.event_date.dt.year.ge(2019))
    # Drop redundant internal round snapshot columns; retained named difference
    # features have explicit observation-count companions.
    for k in ['output_change','absorption_change','accuracy_change','td_defense_change','control_change']:
        for side in ['a','b']:
            for suffix in ['', '_n']:d=d.drop(columns=[side+'_'+k+suffix])
    d=d.sort_values(['event_date','fight_id']).reset_index(drop=True)
    baseline=json.loads((REPORT_DIR/'symmetric_summary.json').read_text())['features']
    allowed=sorted(c for c in d if c.startswith(('a_pre_','b_pre_','diff_','round_prior_')) or c in ['a_age','b_age','a_height_inches','b_height_inches','a_reach_inches','b_reach_inches','a_southpaw','b_southpaw','a_switch','b_switch','a_rookie','b_rookie','rookie_matchup','a_prior_stat_coverage','b_prior_stat_coverage','scheduled_rounds','title_bout','overtime_rounds','a_striking_vs_b_defense','b_striking_vs_a_defense'])
    odd=sorted(c for c in allowed if c.startswith(('diff_','round_prior_')))
    config=dict(default_features=baseline,round_features=round_features,candidate_features=allowed,symmetric_candidate_features=odd,target='target',target_definition='1 if fighter A won, 0 if fighter B won. Draws/NC omitted from modeling rows, retained in history/raw tables.',strict_rule='Every history input uses event_date strictly earlier than target event_date. Same-day bouts are not available to one another.',metadata_excluded=[c for c in d if c not in allowed and c!='target'],historical_profile_caveat='DOB/height/reach/stance use current profile snapshots, not time-attested historical versions.',holdout_caveat='2025-2026 outcomes were examined earlier in this project; this is not a fresh untouched holdout.')
    (dest/'feature_columns.json').write_text(json.dumps(config,indent=2))
    d.to_csv(dest/'matchup_features.csv',index=False);d.to_parquet(dest/'matchup_features.parquet',index=False)
    f.to_csv(dest/'fights.csv',index=False);attrs.reset_index().to_csv(dest/'fighter_attributes.csv',index=False)
    pd.read_parquet(PROCESSED_DIR/'fighters.parquet').to_csv(dest/'fighters.csv',index=False)
    snapshots.to_csv(dest/'pre_fight_snapshots.csv',index=False)
    dictionary=[]
    definitions={
    'observed_fights':'Count of observed prior UFC bouts, including draws and no contests',
    'decisive_fights':'Count of prior bouts with win/loss outcome',
    'wins':'Prior decisive wins','losses':'Prior decisive losses','draws':'Prior draws','no_contests':'Prior no contests',
    'win_rate':'Wins / decisive bouts','recent3_win_rate':'Wins / decisive bouts among last three decisive bouts',
    'layoff_days':'Days since last observed bout','fights_last365':'Observed bouts in preceding 365 days',
    'stat_fights':'Prior bouts with complete accepted paired statistics','minutes':'Total duration in minutes of prior complete-stat bouts',
    'no_history':'1 when there are no prior observed bouts','elo':'Elo initialized at 1500, K=32; NC does not update',
    'finish_win_rate':'KO/TKO (including doctor TKO) or submission wins / wins',
    'sig_str_per_min':'Significant strikes landed / complete-stat fight minutes',
    'sig_absorbed_per_min':'Opponent significant strikes landed / complete-stat fight minutes',
    'sig_accuracy':'Significant strikes landed / attempted','sig_defense':'1 - opponent significant strikes landed / attempted',
    'td_per15':'Takedowns landed per 15 complete-stat minutes','td_attempts_per15':'Takedown attempts per 15 complete-stat minutes',
    'td_accuracy':'Takedowns landed / attempts','td_defense':'1 - opponent takedowns landed / attempts',
    'sub_attempts_per15':'Submission attempts per 15 complete-stat minutes','knockdowns_per15':'Knockdowns scored per 15 complete-stat minutes',
    'control_fraction':'Control seconds / total complete-stat fight seconds',
    'win_streak':'Consecutive prior decisive wins; draws/NC skipped','loss_streak':'Consecutive prior decisive losses; draws/NC skipped','longest_win_streak':'Longest observed decisive winning streak',
    'ko_win_rate':'KO/TKO wins / prior decisive bouts','submission_win_rate':'Submission wins / prior decisive bouts',
    'ko_win_share':'KO/TKO wins / all prior wins','submission_win_share':'Submission wins / all prior wins',
    'ko_loss_rate':'KO/TKO losses / prior decisive bouts','submission_loss_rate':'Submission losses / prior decisive bouts',
    'age':'Age at target event in years from current recorded DOB','height_inches':'Recorded height in inches','reach_inches':'Recorded reach in inches',
    'southpaw':'1 when recorded stance is Southpaw','switch':'1 when recorded stance is Switch','prior_stat_coverage':'Prior complete-stat fights / observed prior fights'}
    for c in d:
        raw=c;prefix=''
        for pre in ['diff_pre_','a_pre_','b_pre_','diff_','a_','b_']:
            if raw.startswith(pre):prefix=pre;raw=raw[len(pre):];break
        description=definitions.get(raw)
        if description is None and raw.startswith(('ko_','submission_','decision_')):description='Count of prior '+raw.replace('_',' ')
        if raw.startswith(('last3_','last5_')):description='Last '+raw[4]+' observed-bout window: '+raw[6:].replace('_',' ')+'; rates use only complete-stat bouts, win rate decisive bouts'
        if c.startswith('round_prior_'):description='Difference A minus B in prior round-3 minus round-1 '+c.removeprefix('round_prior_').removesuffix('_n').replace('_',' ')+('; log1p contributing-bout count' if c.endswith('_n') else '; cumulative sum divided by contributing count + 5; both rounds >=240 seconds')
        if description is None:description=c.replace('_',' ')
        if prefix.startswith('diff_'):description='A minus B: '+description
        elif prefix.startswith('a_'):description='Fighter A: '+description
        elif prefix.startswith('b_'):description='Fighter B: '+description
        dictionary.append(dict(column=c,role='target' if c=='target' else 'candidate_feature' if c in allowed else 'metadata_do_not_train',description=description,pandas_dtype=str(d[c].dtype),missing_count=int(d[c].isna().sum()),missing_fraction=float(d[c].isna().mean()),baseline_feature=c in baseline,missing_semantics='Unknown or zero denominator; never fill before the chronological split',profile_snapshot_feature=any(k in c for k in ['age','height_inches','reach_inches','southpaw','switch']) and c in allowed))
    pd.DataFrame(dictionary).to_csv(dest/'feature_dictionary.csv',index=False)
    print(dict(rows=len(d),columns=len(d.columns),candidate_features=len(allowed),baseline_features=len(baseline),round_features=len(round_features)))

if __name__=='__main__':main()
