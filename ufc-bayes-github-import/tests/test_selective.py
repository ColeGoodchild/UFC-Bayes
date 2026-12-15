import numpy as np
import pandas as pd
import pytest
from ufc_predictor.features.records import add_record_percentages,PERCENTAGE_FIELDS
from ufc_predictor.evaluation.selective import eligible_history,selection_summary


def record_data():
    data=pd.DataFrame()
    for side in ['a','b']:
        data[side+'_pre_decisive_fights']=[0,4,4]
        data[side+'_pre_wins']=[0,2,2]
        data[side+'_pre_ko_wins']=[0,1,0]
        data[side+'_pre_submission_wins']=[0,1,2]
        data[side+'_pre_ko_losses']=[0,1,0]
        data[side+'_pre_submission_losses']=[0,0,1]
    return data


def test_finish_rate_and_win_share_have_distinct_denominators():
    out=add_record_percentages(record_data())
    assert out.a_pre_ko_win_rate.iloc[1]==.25
    assert out.a_pre_ko_win_share.iloc[1]==.5
    assert out.a_pre_submission_win_share.iloc[2]==1
    for field in PERCENTAGE_FIELDS:
        assert pd.isna(out['a_'+field].iloc[0])
        assert out['a_'+field].dropna().between(0,1).all()


def test_percentage_difference_is_odd_and_invalid_counts_rejected():
    d=record_data();d.loc[1,'b_pre_ko_wins']=2
    original=add_record_percentages(d)
    swapped=d.copy()
    for c in d:swapped[c]=d[('b_' if c.startswith('a_') else 'a_')+c[2:]]
    reverse=add_record_percentages(swapped)
    for field in PERCENTAGE_FIELDS:
        np.testing.assert_allclose(original['diff_'+field],-reverse['diff_'+field],equal_nan=True)
    d.loc[1,'a_pre_ko_wins']=5
    with pytest.raises(ValueError):add_record_percentages(d)


def test_two_bouts_means_both_sides_and_unknown_fails():
    d=pd.DataFrame({'a_pre_observed_fights':pd.Series([2,2,1,pd.NA],dtype='Int64'),
                    'b_pre_observed_fights':pd.Series([2,1,3,3],dtype='Int64')})
    assert eligible_history(d).tolist()==[True,False,False,False]


def test_confidence_filters_away_favorites_and_reports_coverage():
    d=pd.DataFrame(dict(candidate=['baseline']*4,training=['all_history']*4,
        probability=[.8,.2,.9,.55],target=[1,0,1,0],
        a_pre_observed_fights=[2,2,1,2],b_pre_observed_fights=[2,3,4,2]))
    report=selection_summary(d,thresholds=(.5,.7,.95))
    assert report.selected.tolist()==[3,2,0]
    assert report.coverage_all.tolist()==[.75,.5,0]
    assert report.favorite_accuracy.iloc[1]==1
    assert report.mean_favorite_probability.iloc[1]==.8
    assert pd.isna(report.log_loss.iloc[2])
