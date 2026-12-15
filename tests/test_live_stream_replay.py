import pytest
from ufc_predictor.live.stream_store import LiveStreamStore

def _envelope(captured='2026-01-01T00:01:00Z'):
    return {'provider':'fixture','captured_at':captured,'observations':[{'provider_fight_id':'f1','round_number':1,'elapsed_seconds':300,'fighter':'A','kind':'cumulative','metric':'sig_str_landed','value':12,'scope':'round','round_complete':True}]}

def test_asof_replay_never_sees_later_available_data(tmp_path):
    s=LiveStreamStore(tmp_path/'live.sqlite3')
    s.ingest_observations(_envelope())
    assert s.replay_fight('f1','2026-01-01T00:00:59Z')==[]
    assert s.replay_fight('f1','2026-01-01T00:01:00Z')[0]['value']==12

def test_append_only(tmp_path):
    s=LiveStreamStore(tmp_path/'live.sqlite3')
    s.ingest_observations({'provider':'x','captured_at':'2026-01-01T00:00:00Z','observations':[]})
    with s.connect() as db:
        with pytest.raises(Exception): db.execute('DELETE FROM batches')

def test_invalid_kind_rejected(tmp_path):
    s=LiveStreamStore(tmp_path/'live.sqlite3')
    row={'provider_fight_id':'f','round_number':1,'elapsed_seconds':0,'fighter':'A','kind':'guess','metric':'x','value':1}
    with pytest.raises(ValueError): s.ingest_observations({'provider':'x','captured_at':'2026-01-01T00:00:00Z','observations':[row]})
