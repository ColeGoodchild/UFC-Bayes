"""All-eligible-fight descriptive and adjusted associations; no causal claims."""
import sys,json,re
from pathlib import Path
import numpy as np,pandas as pd,statsmodels.api as sm
from scipy.stats import norm
from scipy.linalg import qr
from scipy.special import expit
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ufc_predictor.config import DATA_DIR,REPORT_DIR
from ufc_predictor.features.asof import STAT_KEYS

def wilson(k,n):
    if not n:return (np.nan,np.nan)
    p=k/n;z=1.959964;den=1+z*z/n;c=(p+z*z/(2*n))/den;h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den;return c-h,c+h

def regress(data,columns,label,out):
    q=data.dropna(subset=columns+['target']).copy();std=q[columns].std();kept=[c for c in columns if std[c]>1e-10];excluded=[dict(feature=c,reason='constant_complete_case_column') for c in columns if c not in kept];a=q[kept].to_numpy()/std[kept].to_numpy();_,R,piv=qr(a-a.mean(axis=0),mode='economic',pivoting=True);diag=np.abs(np.diag(R));rank=int((diag>max(a.shape)*np.finfo(float).eps*diag.max()*100).sum());keep=sorted(piv[:rank]);excluded.extend(dict(feature=kept[i],reason='exact_dependency') for i in range(len(kept)) if i not in keep);columns=[kept[i] for i in keep]
    (out/(label+'_excluded_columns.json')).write_text(json.dumps(excluded,indent=2));sd=q[columns].std();x=sm.add_constant(q[columns]/sd,has_constant='add');fit=sm.GLM(q.target,x,family=sm.families.Binomial()).fit(cov_type='cluster',cov_kwds={'groups':q.event_id});conf=fit.conf_int();rows=[]
    for c in columns:rows.append(dict(analysis=label,feature=c,n_fights=len(q),coefficient_per_original_unit=float(fit.params[c]/sd[c]),cluster_se_per_unit=float(fit.bse[c]/sd[c]),ci_low=float(conf.loc[c,0]/sd[c]),ci_high=float(conf.loc[c,1]/sd[c]),wald_p=float(fit.pvalues[c])))
    pd.DataFrame(rows).to_csv(out/(label+'_adjusted_coefficients.csv'),index=False);return fit,sd,len(q)

def main():
    out=REPORT_DIR/'research_question_answers';out.mkdir(exist_ok=True);d=pd.read_parquet(DATA_DIR/'notebook/selection/matchup_features.parquet');f=pd.read_parquet(DATA_DIR/'notebook/detailed_rounds/fight_history_full.parquet');r=pd.read_parquet(DATA_DIR/'notebook/detailed_rounds/fighter_rounds_full.parquet');scope=set(d.fight_id);f=f[f.fight_id.isin(scope)];r=r[r.fight_id.isin(scope)]
    def division(value):
        value=str(value)
        for label in ['Light Heavyweight','Heavyweight','Middleweight','Welterweight','Lightweight','Featherweight','Bantamweight','Flyweight','Strawweight']:
            if label.lower() in value.lower():return ('Women\'s ' if 'women' in value.lower() else '')+label
        return 'Catch/Open/Other'
    d['division']=d.weight_class.map(division);r['division']=r.weight_class.map(division)
    # Every model-eligible decisive fight contributes two fighter opportunities.
    sides=[]
    for side,other in [('a','b'),('b','a')]:
        x=pd.DataFrame(dict(fight_id=d.fight_id,event_id=d.event_id,weight_class=d.division,age=d[side+'_age'],opponent_age=d[other+'_age'],stance=d[side+'_stance'],opponent_stance=d[other+'_stance'],reach_advantage=d[side+'_reach_inches']-d[other+'_reach_inches'],layoff_days=d[side+'_pre_layoff_days'],won=d.target.eq(1 if side=='a' else 0),fighter_id=d['fighter_'+side+'_id']));sides.append(x)
    side=pd.concat(sides,ignore_index=True)
    mixed=side[side.stance.eq('Southpaw')&side.opponent_stance.eq('Orthodox')];stance=[]
    for div,g in [('All divisions',mixed)]+list(mixed.groupby('weight_class')):
        lo,hi=wilson(int(g.won.sum()),len(g));stance.append(dict(division=div,n_fights=len(g),southpaw_win_rate=float(g.won.mean()),delta_vs_half=float(g.won.mean()-.5),ci_low=lo,ci_high=hi))
    pd.DataFrame(stance).to_csv(out/'southpaw_vs_orthodox.csv',index=False)
    age_bins=pd.cut(side.age,[0,25,30,32,35,38,41,100],right=False);age=side.assign(age_bin=age_bins.astype(str)).groupby(['weight_class','age_bin'],observed=True).agg(fighter_opportunities=('won','size'),win_rate=('won','mean'),mean_opponent_age=('opponent_age','mean')).reset_index();age.to_csv(out/'age_division_descriptive.csv',index=False)
    light=d.weight_class.str.contains('Flyweight|Bantamweight|Featherweight|Lightweight')&~d.weight_class.str.contains('Light Heavyweight|Women');heavy=d.weight_class.str.contains('Heavyweight')&~d.weight_class.str.contains('Women')
    q=d[d.a_age.notna()&d.b_age.notna()].copy();q['diff_log_minutes']=np.log1p(q.a_pre_minutes)-np.log1p(q.b_pre_minutes);q['diff_log_absorbed']=(np.log1p(q.a_pre_sig_absorbed_per_min.fillna(0)*q.a_pre_minutes)-np.log1p(q.b_pre_sig_absorbed_per_min.fillna(0)*q.b_pre_minutes));q['diff_no_stats']=q.a_pre_stat_fights.eq(0).astype(float)-q.b_pre_stat_fights.eq(0).astype(float)
    cols=['diff_pre_elo','diff_age','diff_log_minutes','diff_log_absorbed','diff_no_stats']+[c for c in q if c.startswith('signal_age_over_')];fit,sd,nage=regress(q,cols,'age_mileage',out)
    curves=[]
    for group in ['light','heavy']:
        for age_value in [25,28,30,32,35,38,40]:
            row={c:0. for c in cols};row['diff_age']=age_value-30
            for knot in [28,32,35,38]:row[f'signal_age_over_{knot}_{group}']=max(age_value-knot,0)-max(30-knot,0)
            x=np.r_[1,np.array([row[c]/sd[c] for c in sd.index])];reverse=x.copy();reverse[1:]=-reverse[1:];zp,zm=float(x@fit.params),float(reverse@fit.params);pp,pm=expit(zp),expit(zm);prob=.5*(pp+1-pm);gradient=.5*(pp*(1-pp)*x-pm*(1-pm)*reverse);se=float(np.sqrt(max(0,gradient@fit.cov_params()@gradient)))
            curves.append(dict(division_group=group,fighter_age=age_value,opponent_age=30,win_probability=float(prob),ci_low=max(0,float(prob-1.96*se)),ci_high=min(1,float(prob+1.96*se)),assumption='Swap-neutral projection; equal Elo, recorded UFC mileage/absorbed strikes and no-stat flags. Retrospective conditional association, not causal or a precise cliff.'))
    pd.DataFrame(curves).to_csv(out/'age_conditional_curves.csv',index=False)
    # Missing age is excluded in physical-factor regressions, never asserted zero.
    qs=d[d.a_age.notna()&d.b_age.notna()].copy();qs['diff_pre_no_stats']=qs.a_pre_stat_fights.eq(0).astype(float)-qs.b_pre_stat_fights.eq(0).astype(float)
    reach_cols=['diff_pre_elo','diff_age','diff_pre_no_stats','diff_height_inches','diff_reach_inches','signal_reach_x_mean_pre_td_attempts_per15','signal_reach_x_mean_pre_sig_str_per_min'];_,_,nreach=regress(qs,reach_cols,'reach_style_win',out)
    stance_rows=d[d.a_stance.isin(['Southpaw','Orthodox'])&d.b_stance.isin(['Southpaw','Orthodox'])&d.a_age.notna()&d.b_age.notna()].copy();_,_,nstance=regress(stance_rows,['diff_pre_elo','diff_age','signal_southpaw_all'],'stance_win',out)
    lay=d.copy();lay['diff_no_stats']=lay.a_pre_stat_fights.eq(0).astype(float)-lay.b_pre_stat_fights.eq(0).astype(float);_,_,nlay=regress(lay,['diff_pre_elo','diff_age','signal_log_layoff','signal_layoff_over_year','signal_age_log_layoff','diff_no_stats'],'layoff_win',out)
    side['layoff_bin']=pd.cut(side.layoff_days/30.4375,[0,6,12,18,24,np.inf],right=False).astype(str);side.groupby('layoff_bin').agg(fighter_opportunities=('won','size'),win_rate=('won','mean')).reset_index().to_csv(out/'layoff_descriptive.csv',index=False)
    # Reach offense/absorption endpoints, using observed count exposure and
    # prior style controls; this is not identification of jabs or kick power.
    rr_totals=r.groupby(['fight_id','fighter_id'])[['sig_str_landed']].sum().reset_index();count_lookup=rr_totals.set_index(['fight_id','fighter_id']).sig_str_landed;duration=f.set_index('fight_id').duration_seconds/60;long=[]
    for own,opp in [('a','b'),('b','a')]:
        q=pd.DataFrame(dict(fight_id=d.fight_id,event_id=d.event_id,division=d.division,reach_advantage=d[own+'_reach_inches']-d[opp+'_reach_inches'],height_difference=d[own+'_height_inches']-d[opp+'_height_inches'],age_difference=d[own+'_age']-d[opp+'_age'],elo_difference=d[own+'_pre_elo']-d[opp+'_pre_elo'],own_prior_output=d[own+'_pre_sig_str_per_min'].fillna(0),opp_prior_output=d[opp+'_pre_sig_str_per_min'].fillna(0),opp_prior_td_attempts=d[opp+'_pre_td_attempts_per15'].fillna(0),own_no_stats=d[own+'_pre_stat_fights'].eq(0).astype(float),opp_no_stats=d[opp+'_pre_stat_fights'].eq(0).astype(float)))
        q['minutes']=q.fight_id.map(duration);q['landed']=[count_lookup.loc[(fid,fighter)] for fid,fighter in zip(d.fight_id,d['fighter_'+own+'_id'])];q['absorbed']=[count_lookup.loc[(fid,fighter)] for fid,fighter in zip(d.fight_id,d['fighter_'+opp+'_id'])];q['reach_x_opp_td']=q.reach_advantage*q.opp_prior_td_attempts;q['reach_x_opp_volume']=q.reach_advantage*q.opp_prior_output;long.append(q)
    counts=pd.concat(long,ignore_index=True);cols=['reach_advantage','height_difference','age_difference','elo_difference','own_prior_output','opp_prior_output','opp_prior_td_attempts','own_no_stats','opp_no_stats','reach_x_opp_td','reach_x_opp_volume'];counts=counts.dropna(subset=cols+['minutes']);counts=counts[counts.minutes.gt(0)];x=pd.concat([counts[cols],pd.get_dummies(counts.division,prefix='division',drop_first=True,dtype=float)],axis=1);x=sm.add_constant(x,has_constant='add');reach_rate=[]
    conditions=[];style=counts[counts.opp_no_stats.eq(0)];median_td=float(style.opp_prior_td_attempts.median());median_volume=float(style.opp_prior_output.median())
    for endpoint in ['landed','absorbed']:
        m=sm.GLM(counts[endpoint],x,family=sm.families.Poisson(),offset=np.log(counts.minutes)).fit(cov_type='cluster',cov_kwds={'groups':counts.event_id});ci=m.conf_int()
        for term in ['reach_advantage','reach_x_opp_td','reach_x_opp_volume']:reach_rate.append(dict(endpoint=endpoint,term=term,n_fighter_opportunities=len(counts),coefficient=float(m.params[term]),ci_low=float(ci.loc[term,0]),ci_high=float(ci.loc[term,1]),rate_ratio_per_unit=float(np.exp(m.params[term])),p_value=float(m.pvalues[term])))
        contrast=pd.Series(0.,index=m.params.index);contrast['reach_advantage']=5;contrast['reach_x_opp_td']=5*median_td;contrast['reach_x_opp_volume']=5*median_volume;effect=float(contrast@m.params);se=float(np.sqrt(contrast@m.cov_params()@contrast));conditions.append(dict(endpoint=endpoint,reach_advantage_inches=5,opponent_prior_td_attempts_per15=median_td,opponent_prior_sig_landed_per_min=median_volume,rate_ratio=float(np.exp(effect)),ci_low=float(np.exp(effect-1.96*se)),ci_high=float(np.exp(effect+1.96*se))))
    pd.DataFrame(conditions).to_csv(out/'reach_typical_opponent_contrasts.csv',index=False)
    pd.DataFrame(reach_rate).to_csv(out/'reach_offense_absorption_rates.csv',index=False)
    # Full-bout decision association; individual judge round scores are absent.
    totals=r.groupby(['fight_id','fighter_id'])[STAT_KEYS].agg(lambda x:x.sum(min_count=len(x))).reset_index();dec=f[f.method.str.contains('Decision',case=False,na=False)].copy()
    for corner in ['a','b']:dec=dec.merge(totals.rename(columns={'fighter_id':'fighter_'+corner+'_id',**{c:corner+'_'+c for c in STAT_KEYS}}),on=['fight_id','fighter_'+corner+'_id'],validate='one_to_one')
    dec['target']=dec.winner.eq('A').astype(int);dec['control_minutes_difference']=(dec.a_control_seconds-dec.b_control_seconds)/60;dec['sig_str_difference_per10']=(dec.a_sig_str_landed-dec.b_sig_str_landed)/10;dec['knockdown_difference']=dec.a_knockdowns-dec.b_knockdowns;dec['takedown_difference']=dec.a_td_landed-dec.b_td_landed;_,_,ndec=regress(dec,['control_minutes_difference','sig_str_difference_per10','knockdown_difference','takedown_difference'],'decision_control_damage_proxies',out)
    # Knockdown conversion by round and division, within the eligible window.
    kd=r[r.knockdowns.gt(0)].merge(f[['fight_id','fighter_a_id','fighter_b_id','winner','method']],on='fight_id',validate='many_to_one');kd['won']=(kd.fighter_id.eq(kd.fighter_a_id)&kd.winner.eq('A'))|(kd.fighter_id.eq(kd.fighter_b_id)&kd.winner.eq('B'));kd['finish_win']=kd.won&kd.method.str.match(r'^(KO|TKO|Submission)\b',case=False,na=False);kd['decision_win']=kd.won&kd.method.str.contains('Decision',case=False,na=False);kd.groupby(['division','round']).agg(fighter_opportunities=('won','size'),win_rate=('won','mean'),finish_win_rate=('finish_win','mean'),decision_win_rate=('decision_win','mean')).reset_index().to_csv(out/'knockdown_conversion_by_division_round.csv',index=False)
    # Exposure-normalized R1/R3 comparisons in all eligible target fights.
    opponents=r[['fight_id','round','fighter_id','sig_str_landed','td_landed','td_attempted','knockdowns']].rename(columns={'fighter_id':'opponent_id',**{c:'opponent_'+c for c in ['sig_str_landed','td_landed','td_attempted','knockdowns']}})
    rr=r.merge(opponents,on=['fight_id','round','opponent_id'],validate='one_to_one');a=rr[rr['round'].eq(1)&rr.round_seconds.ge(240)];b=rr[rr['round'].eq(3)&rr.round_seconds.ge(240)];paired=a.merge(b,on=['fight_id','fighter_id'],suffixes=('_r1','_r3'),validate='one_to_one')
    for phase in ['r1','r3']:
        minute=paired['round_seconds_'+phase]/60
        paired['attempt_rate_'+phase]=paired['sig_str_attempted_'+phase]/minute;paired['absorption_rate_'+phase]=paired['opponent_sig_str_landed_'+phase]/minute;paired['td_defense_'+phase]=1-paired['opponent_td_landed_'+phase]/paired['opponent_td_attempted_'+phase].replace(0,np.nan);paired['control_fraction_'+phase]=paired['control_seconds_'+phase]/paired['round_seconds_'+phase]
    phase_summary={}
    for metric in ['attempt_rate','absorption_rate','td_defense','control_fraction']:
        change=paired[metric+'_r3']-paired[metric+'_r1'];paired[metric+'_change']=change;phase_summary[metric]=dict(n_fighter_bouts=int(change.notna().sum()),mean_change=float(change.mean()),median_change=float(change.median()))
    paired[['fight_id','fighter_id','fighter_name_r1','weight_class_r1']+[c+'_change' for c in phase_summary]].to_csv(out/'round1_to_3_changes.csv',index=False)
    # First five-round designation uses full earlier UFC history, not just targets.
    prior_five={};five_records=[];full=pd.read_parquet(DATA_DIR/'notebook/detailed_rounds/fight_history_full.parquet');full.event_date=pd.to_datetime(full.event_date)
    for day,group in full.sort_values(['event_date','fight_id']).groupby('event_date'):
        pending=[]
        for row in group.to_dict('records'):
            if row['scheduled_rounds']!=5:continue
            for fid in [row['fighter_a_id'],row['fighter_b_id']]:
                if row['fight_id'] in scope:five_records.append(dict(fight_id=row['fight_id'],fighter_id=fid,first_observed_five_round=prior_five.get(fid,0)==0))
                pending.append(fid)
        for fid in pending:prior_five[fid]=prior_five.get(fid,0)+1
    five=r.merge(pd.DataFrame(five_records),on=['fight_id','fighter_id'],validate='many_to_one');five['phase']=np.where(five['round'].le(3),'early','late');agg=five.groupby(['fight_id','fighter_id','first_observed_five_round','phase'])[['sig_str_landed','sig_str_attempted','td_landed','td_attempted']].sum();agg['sig_accuracy']=agg.sig_str_landed/agg.sig_str_attempted.replace(0,np.nan);agg['td_accuracy']=agg.td_landed/agg.td_attempted.replace(0,np.nan);wide=agg[['sig_accuracy','td_accuracy']].unstack('phase');wide.columns=['_'.join(c) for c in wide.columns];wide=wide.dropna(subset=['sig_accuracy_early','sig_accuracy_late']).reset_index();wide['sig_accuracy_change']=wide.sig_accuracy_late-wide.sig_accuracy_early;wide['td_accuracy_change']=wide.td_accuracy_late-wide.td_accuracy_early;wide.to_csv(out/'five_round_phase_changes.csv',index=False);five_summary=wide.groupby('first_observed_five_round').agg(fighter_bouts=('fight_id','size'),mean_sig_accuracy_change=('sig_accuracy_change','mean'),mean_td_accuracy_change=('td_accuracy_change','mean'),td_accuracy_defined=('td_accuracy_change','count')).reset_index();five_summary.to_csv(out/'five_round_summary.csv',index=False)
    summary=dict(round1_to_3_fights=int(paired.fight_id.nunique()),round1_to_3=phase_summary,five_round_summaries=five_summary.to_dict('records'),eligible_target_fights=len(d),scope='All original 6230 eligible decisive targets; rookies included. Research may use complete-case subsets when physical attributes are unavailable; each regression n is reported.',southpaw_mixed_fights=len(mixed),southpaw_win_rate=float(mixed.won.mean()),southpaw_delta_vs_half=float(mixed.won.mean()-.5),adjusted_sample_counts=dict(age_mileage=nage,reach_style=nreach,stance=nstance,layoff=nlay,decisions=ndec),age_curves=curves,limitations=['Associations, not causal effects; current profiles are not historically attested.','Recorded UFC absorbed strikes/time are incomplete proxies for career damage.','No unique age or inactivity cliff follows from predefined spline knots.','Opponent Elo/style proxies cannot certify elite pressure wrestling.','Control and strike effects on decisions do not identify visible damage or individual judge bias.','Fouls, point deductions, weight-cut/short-notice, altitude/camp and exact KD timestamps are not sufficiently annotated.','Cluster-robust event standard errors address shared events, not all repeated-fighter confounding or multiple hypothesis searches.'])
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps({k:v for k,v in summary.items() if k!='age_curves'},indent=2))
if __name__=='__main__':main()
