import pandas as pd
from ufc_predictor.features.historical import build_pre_fight_history

def test_current_fight_is_excluded():
    fights = pd.DataFrame([
        {"fight_id":"f1","event_date":"2020-01-01","fighter_a_id":"a","fighter_b_id":"b","winner":"A"},
        {"fight_id":"f2","event_date":"2020-02-01","fighter_a_id":"a","fighter_b_id":"c","winner":"B"},
    ])
    stats = pd.DataFrame([
        {"fight_id":"f1","fighter_id":"a","sig_str_landed":10,"sig_str_attempted":20},
        {"fight_id":"f1","fighter_id":"b","sig_str_landed":5,"sig_str_attempted":10},
        {"fight_id":"f2","fighter_id":"a","sig_str_landed":100,"sig_str_attempted":100},
        {"fight_id":"f2","fighter_id":"c","sig_str_landed":1,"sig_str_attempted":2},
    ])
    out = build_pre_fight_history(fights, stats)
    row = out[(out.fight_id=="f2") & (out.fighter_id=="a")].iloc[0]
    assert row.pre_sig_str_landed_sum == 10
    assert row.pre_sig_str_attempted_sum == 20
