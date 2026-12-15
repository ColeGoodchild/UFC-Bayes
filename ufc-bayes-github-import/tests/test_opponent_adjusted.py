import numpy as np
import pandas as pd
import pytest
from ufc_predictor.features.opponent_adjusted import build_opponent_adjusted,add_adjusted_differences
from ufc_predictor.evaluation.odd_calibration import OddCalibrator


def inputs():
    fights=pd.DataFrame([dict(fight_id=f'f{i}',event_id=f'e{i}',event_date=date,fighter_a_id='a',fighter_b_id=other,winner='A',duration_seconds=900) for i,date,other in [(1,'2020-01-01','b'),(2,'2020-02-01','b'),(3,'2020-02-01','c'),(4,'2020-03-01','b')]])
    stats=pd.DataFrame([dict(fight_id=f.fight_id,fighter_id=fid,sig_str_landed=(20 if f.fight_id=='f1' else 40) if fid=='a' else (10 if f.fight_id=='f1' else 20),td_landed=(2 if f.fight_id=='f1' else 4) if fid=='a' else 1) for f in fights.itertuples() for fid in [f.fighter_a_id,f.fighter_b_id]])
    return fights,stats


def test_opponent_reference_is_pre_encounter_and_current_fight_excluded():
    f,s=inputs();profiles=build_opponent_adjusted(f,s)
    row=profiles[(profiles.fight_id=='f4')&(profiles.fighter_id=='a')].iloc[0]
    assert row.pre_adjusted_sig_offense_residual==pytest.approx((40-20)/15)
    assert row.pre_adjusted_td_offense_residual==pytest.approx(4-2)
    assert row.pre_adjusted_observed_fights==1
    assert row.opponent_history_latest_date==pd.Timestamp('2020-02-01')


def test_same_day_current_and_future_mutations_do_not_change_prior_profiles():
    f,s=inputs();original=build_opponent_adjusted(f,s)
    s.loc[s.fight_id.isin(['f2','f3','f4']),['sig_str_landed','td_landed']]=999
    f.loc[f.fight_id.isin(['f2','f3','f4']),'winner']='B'
    changed=build_opponent_adjusted(f,s)
    ids=['f1','f2','f3']
    pd.testing.assert_frame_equal(original[original.fight_id.isin(ids)],changed[changed.fight_id.isin(ids)])


def test_adjusted_differences_reverse_sign_when_corners_swap():
    f,s=inputs();profiles=build_opponent_adjusted(f,s)
    a=add_adjusted_differences(f,profiles)
    reversed_f=f.copy();reversed_f[['fighter_a_id','fighter_b_id']]=f[['fighter_b_id','fighter_a_id']].to_numpy()
    b=add_adjusted_differences(reversed_f,profiles)
    cols=[c for c in a if c.startswith('diff_')]
    np.testing.assert_allclose(a[cols],-b[cols],equal_nan=True)


def test_calibration_preserves_symmetry_boundaries_and_ranking():
    p=np.array([.05,.15,.3,.6,.8,.95]);y=np.array([0,1,0,1,0,1])
    cal=OddCalibrator().fit(p,y);test=np.array([0,.01,.1,.5,.9,.99,1])
    out=cal.predict(test)
    assert 0<=cal.slope_<=3
    np.testing.assert_allclose(out+cal.predict(1-test),1,atol=1e-12)
    assert out[3]==.5 and np.all(np.diff(out)>=0)


def test_invalid_calibration_sample_rejected():
    with pytest.raises(ValueError,match='Invalid'):OddCalibrator().fit([.2,np.nan],[0,1])
    with pytest.raises(ValueError,match='Invalid'):OddCalibrator().fit([1.2],[1])
