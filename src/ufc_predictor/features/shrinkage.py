"""Fold-fitted common priors, side-wise shrinkage, and odd coverage features."""
import numpy as np
import pandas as pd

WIN_RATES={'pre_win_rate','pre_recent3_win_rate','pre_finish_win_rate'}
STAT_RATES={'pre_sig_str_per_min','pre_sig_absorbed_per_min','pre_sig_accuracy','pre_sig_defense','pre_td_per15','pre_td_attempts_per15','pre_td_accuracy','pre_td_defense','pre_sub_attempts_per15','pre_knockdowns_per15','pre_control_fraction'}


class HistoryShrinkage:
    def __init__(self,base_features,strength=3,adjusted=False,fill_sides=True,indicators=True):
        if strength<0:raise ValueError('Shrinkage strength must be nonnegative')
        self.base_features=list(base_features);self.strength=strength;self.adjusted=adjusted;self.fill_sides=fill_sides;self.indicators=indicators

    def fit(self,train):
        self.priors_={}
        for feature in self.base_features:
            field=feature.removeprefix('diff_')
            if field not in WIN_RATES|STAT_RATES:continue
            values=pd.concat([train['a_'+field],train['b_'+field]])
            self.priors_[field]=float(values.mean()) if values.notna().any() else (.5 if field in WIN_RATES else 0.)
        return self

    def exposure(self,data,side,field):
        if field=='pre_finish_win_rate':n=data[side+'_pre_wins']
        elif field in WIN_RATES:
            n=data[side+'_pre_decisive_fights']
            if field=='pre_recent3_win_rate':n=n.clip(upper=3)
        else:n=data[side+'_pre_stat_fights']
        return n.fillna(0).clip(lower=0).astype(float)

    def transform(self,data):
        result=data[self.base_features].copy().astype(float)
        for field,prior in self.priors_.items():
            adjusted=[];missing=[]
            for side in ['a','b']:
                value=data[side+'_'+field].astype(float);n=self.exposure(data,side,field)
                weight=n/(n+self.strength) if self.strength else (n>0).astype(float)
                adjusted.append(prior+weight*(value.fillna(prior)-prior));missing.append(value.isna().astype(float))
            result['diff_'+field]=adjusted[0]-adjusted[1]
            if not self.fill_sides:result['diff_'+field]=result['diff_'+field].mask((missing[0]+missing[1])>0)
            if self.indicators:result['diff_missing_'+field]=missing[0]-missing[1]
        if self.adjusted:
            fields=['pre_adjusted_sig_offense_residual','pre_adjusted_sig_defense_residual','pre_adjusted_td_offense_residual','pre_adjusted_td_defense_residual']
            for field in fields:
                sides=[];missing=[]
                for side in ['a','b']:
                    value=data[side+'_'+field].astype(float);n=data[side+'_pre_adjusted_observed_fights'].fillna(0).clip(lower=0)
                    sides.append(value.fillna(0)*(n/(n+self.strength) if self.strength else (n>0).astype(float)));missing.append(value.isna().astype(float))
                result['diff_shrunk_'+field]=sides[0]-sides[1]
                if not self.fill_sides:result['diff_shrunk_'+field]=result['diff_shrunk_'+field].mask((missing[0]+missing[1])>0)
                if self.indicators:result['diff_missing_'+field]=missing[0]-missing[1]
            result['diff_adjusted_coverage']=data.a_pre_adjusted_observed_fights-data.b_pre_adjusted_observed_fights
        return result
