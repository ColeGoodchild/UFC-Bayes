import pandas as pd
from ufc_predictor.features.asof import build_snapshots, build_matchups, STAT_KEYS


def inputs():
    fights=pd.DataFrame([dict(fight_id=f'f{i}',event_id=f'e{i}',event_date=date,fighter_a_id='a',fighter_b_id=b,winner=w,method='KO/TKO',duration_seconds=300) for i,date,b,w in [(1,'2020-01-01','b','A'),(2,'2020-01-01','c','B'),(3,'2020-02-01','b','draw'),(4,'2020-03-01','b','no_contest'),(5,'2020-04-01','b','A')]])
    stats=pd.DataFrame([dict(fight_id=f.fight_id,fighter_id=fid,**{k:10 for k in STAT_KEYS}) for f in fights.itertuples() for fid in [f.fighter_a_id,f.fighter_b_id]])
    return fights,stats


def test_same_day_fights_are_excluded():
    f,s=inputs();out=build_snapshots(f,s)
    assert out[out.fight_id.isin(['f1','f2'])].pre_observed_fights.eq(0).all()
    row=out[(out.fight_id=='f3')&(out.fighter_id=='a')].iloc[0]
    assert row.pre_observed_fights==2
    assert row.pre_sig_str_per_min==2


def test_current_and_future_mutations_cannot_change_prior_features():
    f,s=inputs();original=build_snapshots(f,s)
    s.loc[s.fight_id.isin(['f3','f4','f5']),STAT_KEYS]=999
    f.loc[f.fight_id.isin(['f3','f4','f5']),'winner']='B'
    changed=build_snapshots(f,s)
    pd.testing.assert_frame_equal(original[original.fight_id.isin(['f1','f2','f3'])],changed[changed.fight_id.isin(['f1','f2','f3'])])


def test_draws_and_nc_are_retained_but_not_binary_targets():
    f,s=inputs();out=build_snapshots(f,s);data=build_matchups(f,out)
    assert set(data.fight_id)=={'f1','f2','f5'}
    assert not set(['winner','method','duration_seconds']).intersection(data.columns)
    row=out[(out.fight_id=='f5')&(out.fighter_id=='a')].iloc[0]
    assert row.pre_draws==1 and row.pre_no_contests==1
    assert row.pre_decisive_fights==2 and row.pre_win_rate==.5


def test_rolling_last3_excludes_older_bout_and_current_bout():
    f,s=inputs()
    s.loc[(s.fight_id=='f1')&(s.fighter_id=='a'),'sig_str_landed']=100
    s.loc[(s.fight_id=='f5')&(s.fighter_id=='a'),'sig_str_landed']=999
    out=build_snapshots(f,s)
    row=out[(out.fight_id=='f5')&(out.fighter_id=='a')].iloc[0]
    assert row.pre_last3_observed_fights==3
    assert row.pre_last3_sig_per_min==2
    assert row.pre_last5_sig_per_min==6.5
    assert row.pre_last3_win_rate==0
