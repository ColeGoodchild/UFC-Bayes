from pathlib import Path
import pandas as pd
from ufc_predictor.features.signal_research import add_signal_features
ROOT=Path(__file__).parents[1]/'data/processed'


def test_same_day_results_and_stats_cannot_change_pre_event_features():
    d=pd.read_parquet(ROOT/'development_rolling_dataset.parquet').sort_values('event_date').head(80)
    end=pd.to_datetime(d.event_date).max()
    f=pd.read_parquet(ROOT/'fights.parquet');f=f[pd.to_datetime(f.event_date)<=end].copy()
    s=pd.read_parquet(ROOT/'fight_stats.parquet');a=pd.read_parquet(ROOT/'fighter_attributes.parquet')
    before,groups=add_signal_features(d,f,s,a)
    ids=f.loc[pd.to_datetime(f.event_date).eq(end),'fight_id']
    f.loc[f.fight_id.isin(ids),'winner']='A';f.loc[f.fight_id.isin(ids),'method']='KO/TKO'
    s=s.copy();s.loc[s.fight_id.isin(ids),'knockdowns']=20
    after,_=add_signal_features(d,f,s,a)
    cols=sum(groups.values(),[])
    pd.testing.assert_frame_equal(before.loc[before.event_date.eq(end),cols],after.loc[after.event_date.eq(end),cols])
