import pytest
from ufc_predictor.live.market_quote import validate_quote
from ufc_predictor.live.stream_store import LiveStreamStore
from ufc_predictor.live.sportradar_contract import adapt_verified_mapping, require_live_signal_eligibility


def _quote(**overrides):
    q = {"quote_id":"q1", "source":"fixture", "event_id":"evt1", "bookmaker":"book1",
         "fighter_a":"A", "fighter_b":"B", "odds_a":2.1, "odds_b":1.8,
         "observed_at":"2026-01-01T00:00:00Z", "received_at":"2026-01-01T00:00:02Z", "status":"active"}
    q.update(overrides)
    return q


def test_quote_validation_and_event_mapping():
    assert validate_quote(_quote(), expected_event_id="evt1")["age_seconds"] == 2
    with pytest.raises(ValueError): validate_quote(_quote(), expected_event_id="wrong")
    with pytest.raises(ValueError): validate_quote(_quote(odds_a=1.0))
    with pytest.raises(ValueError): validate_quote(_quote(observed_at="2026-01-01T00:00:03Z"))
    with pytest.raises(ValueError): validate_quote(_quote(status="suspended"))
    with pytest.raises(ValueError): validate_quote(_quote(), max_age_seconds=1)


def test_quote_store_idempotency_correction_and_asof(tmp_path):
    store = LiveStreamStore(tmp_path / "stream.sqlite3")
    first = store.ingest_market_quote(_quote())
    assert store.ingest_market_quote(_quote()) == first
    assert len(store.replay_market_quotes("evt1", "2026-01-01T00:00:01Z")) == 0
    assert len(store.replay_market_quotes("evt1", "2026-01-01T00:00:02Z")) == 1
    with pytest.raises(ValueError): store.ingest_market_quote(_quote(odds_a=2.2))
    correction = _quote(quote_id="q2", odds_a=2.2, observed_at="2026-01-01T00:00:03Z",
                        received_at="2026-01-01T00:00:04Z", correction_of_quote_id="q1")
    store.ingest_market_quote(correction)
    latest = store.replay_market_quotes("evt1", "2026-01-01T00:00:05Z")
    assert len(latest) == 1 and latest[0]["quote_id"] == "q2"
    with pytest.raises(ValueError):
        store.ingest_market_quote(_quote(quote_id="q3", correction_of_quote_id="missing"))


def test_verified_mapping_requires_explicit_paths_and_ids():
    payload = {"r": 1, "clock": 300, "fighter": "p1", "sig": 12}
    mapping = {"round_number":"r", "elapsed_seconds":"clock", "rows":[
        {"fighter_key":"fighter", "metric":"sig_str_landed", "value_key":"sig"}]}
    env = adapt_verified_mapping(payload, mapping=mapping, captured_at="2026-01-01T00:01:00Z",
                                 fight_id="fight", fighter_ids={"p1":"fighter-A"}, fixture=True)
    assert env["observations"][0]["fighter"] == "fighter-A"
    with pytest.raises(ValueError): require_live_signal_eligibility(env, entitlement_verified=True, operator_authorized=True)
    with pytest.raises(ValueError):
        adapt_verified_mapping(payload, mapping=mapping, captured_at="2026-01-01T00:01:00Z",
                               fight_id="fight", fighter_ids={"other":"fighter-A"})


def test_signal_gate_requires_provenance_entitlement_and_authorization():
    live = {"provenance":"live_verified"}
    with pytest.raises(ValueError): require_live_signal_eligibility(live)
    with pytest.raises(ValueError): require_live_signal_eligibility(live, entitlement_verified=True)
    require_live_signal_eligibility(live, entitlement_verified=True, operator_authorized=True)
