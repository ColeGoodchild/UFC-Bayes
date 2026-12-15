import pandas as pd
import pytest
from ufc_predictor.features.records import build_record_snapshots,add_record_differences,RECORD_FIELDS


def fights():
    return pd.DataFrame([dict(fight_id=f'f{i}',fighter_a_id='a',fighter_b_id=f'b{i}',event_date=date,winner=w,method=m)
        for i,date,w,m in [(1,'2020-01-01','A','KO/TKO'),(2,'2020-02-01','A','Submission'),
        (3,'2020-03-01','draw','Decision - Unanimous'),(4,'2020-04-01','no_contest','KO/TKO'),
        (5,'2020-05-01','B','Decision - Split'),(6,'2020-06-01','A','Submission')]])


def test_records_exclude_current_and_future_outcomes():
    f=fights();original=build_record_snapshots(f)
    changed=f.copy();changed.loc[changed.fight_id.isin(['f5','f6']),['winner','method']]=['A','KO/TKO']
    new=build_record_snapshots(changed)
    pd.testing.assert_frame_equal(original[original.fight_id!='f6'],new[new.fight_id!='f6'])
    row=original[(original.fight_id=='f5')&(original.fighter_id=='a')].iloc[0]
    assert row.pre_win_streak==2 and row.pre_longest_win_streak==2
    assert row.pre_ko_wins==1 and row.pre_submission_wins==1
    assert row.pre_decision_wins==0
    row=original[(original.fight_id=='f6')&(original.fighter_id=='a')].iloc[0]
    assert row.pre_loss_streak==1 and row.pre_win_streak==0 and row.pre_decision_losses==1


def test_same_date_does_not_update_streaks_between_fights():
    f=fights();f.loc[f.fight_id=='f2','event_date']='2020-01-01'
    out=build_record_snapshots(f)
    assert out[out.fight_id.isin(['f1','f2'])][RECORD_FIELDS].eq(0).all().all()


def test_difference_features_reverse_with_corners():
    f=fights();p=build_record_snapshots(f);x=add_record_differences(f,p)
    swapped=f.copy();swapped[['fighter_a_id','fighter_b_id']]=f[['fighter_b_id','fighter_a_id']].to_numpy()
    y=add_record_differences(swapped,p)
    for field in RECORD_FIELDS:assert x['diff_'+field].eq(-y['diff_'+field]).all()
    with pytest.raises(ValueError):build_record_snapshots(pd.concat([f,f.iloc[:1]]))
