import pytest
from ufc_predictor.live.provider_adapter import validate_canonical_envelope
from ufc_predictor.live.round_state_adapter import build_round_state_features, IncompleteRoundState, STATE_FEATURES
from ufc_predictor.live.stream_store import LiveStreamStore

METRICS = {
    'knockdowns': 0, 'sig_str_landed': 20, 'sig_str_attempted': 35,
    'total_str_landed': 30, 'total_str_attempted': 45, 'td_landed': 1,
    'td_attempted': 2, 'sub_attempts': 0, 'control_seconds': 45,
}

def rows_for_round(rnd, a=None, b=None):
    a = a or METRICS
    b = b or {**METRICS, 'sig_str_landed': 12, 'sig_str_attempted': 30, 'td_landed': 0, 'control_seconds': 10}
    rows = []
    for fighter, stats in [('A', a), ('B', b)]:
        for metric, value in stats.items():
            rows.append({'provider_fight_id':'fight-1','round_number':rnd,'elapsed_seconds':300,
                         'fighter':fighter,'kind':'cumulative','metric':metric,'value':value,
                         'scope':'round','round_complete':True})
    return rows

def test_adapter_builds_all_features_and_is_a_b_symmetric():
    rows = rows_for_round(1) + rows_for_round(2)
    ab = build_round_state_features(rows, 'A', 'B', 2)
    ba = build_round_state_features(rows, 'B', 'A', 2)
    assert set(ab) == set(STATE_FEATURES)
    for key in STATE_FEATURES:
        assert ab[key] == pytest.approx(-ba[key])

def test_missing_metric_is_not_imputed_to_zero():
    rows = rows_for_round(1)
    rows = [r for r in rows if not (r['fighter'] == 'A' and r['metric'] == 'td_landed')]
    with pytest.raises(IncompleteRoundState, match='missing A R1 metrics'):
        build_round_state_features(rows, 'A', 'B', 1)

def test_incomplete_round_rejected():
    rows = rows_for_round(1)
    rows[0]['round_complete'] = False
    with pytest.raises(ValueError, match='round_complete=true'):
        validate_canonical_envelope({'provider':'fixture','captured_at':'2026-01-01T00:00:00Z','observations':rows})

def test_fight_total_scope_rejected():
    rows = rows_for_round(1)
    rows[0]['scope'] = 'fight'
    with pytest.raises(ValueError, match="scope='round'"):
        validate_canonical_envelope({'provider':'fixture','captured_at':'2026-01-01T00:00:00Z','observations':rows})

def test_store_persists_completion_and_scope_and_asof_is_utc_normalized(tmp_path):
    store = LiveStreamStore(tmp_path/'stream.sqlite')
    rows = rows_for_round(1)
    envelope = {'provider':'fixture','captured_at':'2026-01-01T01:00:00+01:00','observations':rows}
    store.ingest_observations(envelope)
    replay = store.replay_fight('fight-1','2026-01-01T00:00:00Z')
    assert len(replay) == 18
    assert all(r['round_complete'] == 1 and r['scope'] == 'round' for r in replay)
    assert build_round_state_features(replay, 'A', 'B', 1)['cum_sig_rate_diff'] > 0

def test_mixed_metric_clocks_rejected():
    rows = rows_for_round(1)
    rows[0]['elapsed_seconds'] = 299
    with pytest.raises(IncompleteRoundState, match='mixed elapsed clocks'):
        build_round_state_features(rows, 'A', 'B', 1)
