import json
from pathlib import Path
import pytest
from ufc_predictor.providers.ufcalendar_rounds import adapt_completed_fight_rounds, UFCalendarSchemaError

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = json.loads((ROOT / "fight_93366_rounds.json").read_text(encoding="utf-8-sig"))

def adapt(payload=SAMPLE, **kwargs):
    return adapt_completed_fight_rounds(payload, fight_id=93366, fighter_a_id=177,
        fighter_b_id=111, fight_status="completed", captured_at="2026-12-15T14:20:00Z", **kwargs)

def test_maps_observed_provider_payload_to_18_metrics_per_fighter():
    env = adapt()
    assert env["provider"] == "ufcalendar"
    assert len(env["observations"]) == 18
    a = [r for r in env["observations"] if r["fighter"] == "A"]
    b = [r for r in env["observations"] if r["fighter"] == "B"]
    assert len(a) == len(b) == 9
    assert {r["elapsed_seconds"] for r in env["observations"]} == {58}
    assert next(r["value"] for r in b if r["metric"] == "knockdowns") == 1
    assert not any("source_event_at" in r for r in env["observations"])

def test_refuses_uncompleted_fight():
    with pytest.raises(UFCalendarSchemaError, match="only completed"):
        adapt_completed_fight_rounds(SAMPLE, fight_id=93366, fighter_a_id=177,
            fighter_b_id=111, fight_status="in_progress", captured_at="2026-12-15T14:20:00Z")

def test_refuses_wrong_fight_id():
    payload = {**SAMPLE, "meta": {"fight_id": 123}}
    with pytest.raises(UFCalendarSchemaError, match="fight_id"):
        adapt(payload)

def test_refuses_unknown_fighter():
    payload = json.loads(json.dumps(SAMPLE)); payload["data"][0]["fighter_id"] = 999
    with pytest.raises(UFCalendarSchemaError, match="unknown fighter"):
        adapt(payload)

def test_refuses_corner_identity_mismatch():
    payload = json.loads(json.dumps(SAMPLE)); payload["data"][0]["corner"] = "b"
    with pytest.raises(UFCalendarSchemaError, match="corner"):
        adapt(payload)

def test_refuses_missing_metric_instead_of_imputing_zero():
    payload = json.loads(json.dumps(SAMPLE)); del payload["data"][0]["takedowns_landed"]
    with pytest.raises(UFCalendarSchemaError, match="takedowns_landed"):
        adapt(payload)

def test_refuses_duplicate_fighter_round_row():
    payload = json.loads(json.dumps(SAMPLE)); payload["data"].append(payload["data"][0])
    with pytest.raises(UFCalendarSchemaError, match="duplicate"):
        adapt(payload)

def test_refuses_inconsistent_elapsed_duration():
    payload = json.loads(json.dumps(SAMPLE)); payload["data"][1]["distance_time_sec"] = 56
    with pytest.raises(UFCalendarSchemaError, match="durations disagree"):
        adapt(payload)

def test_requires_timezone_aware_import_timestamp():
    with pytest.raises(UFCalendarSchemaError, match="timezone"):
        adapt_completed_fight_rounds(SAMPLE, fight_id=93366, fighter_a_id=177,
            fighter_b_id=111, fight_status="completed", captured_at="2026-12-15T14:20:00")
