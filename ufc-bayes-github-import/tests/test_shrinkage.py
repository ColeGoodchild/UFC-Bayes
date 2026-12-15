import numpy as np
import pandas as pd
import pytest
from ufc_predictor.features.shrinkage import HistoryShrinkage


def rows():
    return pd.DataFrame(dict(a_pre_win_rate=[.8,.7],b_pre_win_rate=[.2,.3],a_pre_decisive_fights=[10,5],b_pre_decisive_fights=[10,5],a_pre_stat_fights=[10,5],b_pre_stat_fights=[10,5],a_pre_wins=[8,3],b_pre_wins=[2,2],diff_pre_win_rate=[.6,.4]))


def test_training_prior_and_known_side_survive_missing_other_side():
    transform=HistoryShrinkage(['diff_pre_win_rate'],3).fit(rows())
    assert transform.priors_['pre_win_rate']==pytest.approx(.5)
    test=rows().iloc[:1].copy();test['b_pre_win_rate']=np.nan;test['diff_pre_win_rate']=np.nan;test['b_pre_decisive_fights']=0
    out=transform.transform(test)
    assert out.diff_pre_win_rate.iloc[0]==pytest.approx(.3*10/13)
    assert out.diff_missing_pre_win_rate.iloc[0]==-1


def test_zero_exposure_gives_neutral_difference_and_stronger_prior_shrinks_more():
    test=rows().iloc[:1].copy()
    small=HistoryShrinkage(['diff_pre_win_rate'],3).fit(rows()).transform(test)
    large=HistoryShrinkage(['diff_pre_win_rate'],10).fit(rows()).transform(test)
    assert abs(large.diff_pre_win_rate.iloc[0])<abs(small.diff_pre_win_rate.iloc[0])
    test[['a_pre_decisive_fights','b_pre_decisive_fights']]=0
    neutral=HistoryShrinkage(['diff_pre_win_rate'],3).fit(rows()).transform(test)
    assert neutral.diff_pre_win_rate.iloc[0]==0


def test_adjusted_features_and_missingness_preserve_swapped_signs():
    data=rows();data['a_pre_adjusted_observed_fights']=[1,10];data['b_pre_adjusted_observed_fights']=[0,2]
    for field in ['sig_offense_residual','sig_defense_residual','td_offense_residual','td_defense_residual']:
        data['a_pre_adjusted_'+field]=[2,3];data['b_pre_adjusted_'+field]=[np.nan,-1]
    transform=HistoryShrinkage(['diff_pre_win_rate'],3,True).fit(data)
    reversed_data=data.copy()
    for column in data:
        if column.startswith('a_'):reversed_data[column]=data['b_'+column[2:]]
        elif column.startswith('b_'):reversed_data[column]=data['a_'+column[2:]]
        elif column.startswith('diff_'):reversed_data[column]=-data[column]
    np.testing.assert_allclose(transform.transform(data),-transform.transform(reversed_data),equal_nan=True)
    assert transform.transform(data).diff_shrunk_pre_adjusted_sig_offense_residual.iloc[0]==.5


def test_unseen_data_cannot_change_fitted_prior():
    transform=HistoryShrinkage(['diff_pre_win_rate']).fit(rows());prior=dict(transform.priors_)
    future=rows();future[['a_pre_win_rate','b_pre_win_rate']]=.99
    transform.transform(future)
    assert transform.priors_==prior


def test_no_shrinkage_no_fill_no_flags_matches_original_observed_differences():
    data=rows();transform=HistoryShrinkage(['diff_pre_win_rate'],0,fill_sides=False,indicators=False).fit(data)
    out=transform.transform(data)
    assert list(out)==['diff_pre_win_rate']
    np.testing.assert_allclose(out.diff_pre_win_rate,data.diff_pre_win_rate)


def test_missingness_preservation_and_flags_are_independent_controls():
    data=rows();data.loc[0,'b_pre_win_rate']=np.nan;data.loc[0,'diff_pre_win_rate']=np.nan
    original_mode=HistoryShrinkage(['diff_pre_win_rate'],0,fill_sides=False,indicators=True).fit(rows()).transform(data)
    fill_mode=HistoryShrinkage(['diff_pre_win_rate'],0,fill_sides=True,indicators=False).fit(rows()).transform(data)
    assert pd.isna(original_mode.diff_pre_win_rate.iloc[0])
    assert original_mode.diff_missing_pre_win_rate.iloc[0]==-1
    assert fill_mode.diff_pre_win_rate.iloc[0]==pytest.approx(.3)
    assert 'diff_missing_pre_win_rate' not in fill_mode


def test_zero_strength_with_zero_exposure_does_not_divide_by_zero():
    data=rows();data[['a_pre_decisive_fights','b_pre_decisive_fights']]=0
    out=HistoryShrinkage(['diff_pre_win_rate'],0).fit(rows()).transform(data)
    assert np.isfinite(out.to_numpy()).all() and out.diff_pre_win_rate.eq(0).all()
