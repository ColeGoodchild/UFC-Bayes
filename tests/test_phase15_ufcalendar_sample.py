import json
from pathlib import Path
import pytest
from scripts.collect_ufcalendar_sample import choose_fights, sample_strata, validate_pair

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_ROUNDS = json.loads((ROOT / "fight_93366_rounds.json").read_text(encoding="utf-8-sig"))


def fight(fid, scheduled, method, result_round):
    return {"id": fid, "status": "completed", "scheduled_rounds": scheduled,
            "fighter_a": {"id": 177, "name": "A"}, "fighter_b": {"id": 111, "name": "B"},
            "result": {"method": method, "method_normalized": method.lower().replace("/", "_"), "round": result_round}}


def test_strata_identifies_decisions_and_finish_rounds():
    assert "three_round_decision" in sample_strata(fight(1, 3, "Decision - Unanimous", 3))
    assert "five_round_decision" in sample_strata(fight(2, 5, "Decision - Split", 5))
    assert "round_2_finish" in sample_strata(fight(3, 3, "KO/TKO", 2))
    assert "round_3_finish" in sample_strata(fight(4, 3, "Submission", 3))
    assert "late_finish" in sample_strata(fight(5, 5, "KO/TKO", 4))


def test_selector_chooses_distinct_fights_for_strata():
    rows = [fight(1, 3, "Decision - Unanimous", 3), fight(2, 5, "Decision - Split", 5),
            fight(3, 3, "KO/TKO", 2), fight(4, 3, "Submission", 3), fight(5, 5, "KO/TKO", 4)]
    selected, covered = choose_fights(rows)
    assert len(selected) == 5
    assert len({x["id"] for x in selected}) == 5
    assert len(covered) == 5


def test_validate_pair_checks_adapter_and_feature_rows():
    f = {"id": 93366, "status": "completed", "scheduled_rounds": 5,
         "fighter_a": {"id": 177, "name": "Charles Oliveira"},
         "fighter_b": {"id": 111, "name": "Diego Lopes"},
         "result": {"method": "KO/TKO", "method_normalized": "ko_tko", "round": 1}}
    # The one-round sample is a schema smoke test, not one of the planned strata.
    report = validate_pair(f, SAMPLE_ROUNDS, "2026-12-15T14:20:00Z")
    assert report["rounds_observed"] == [1]
    assert report["observation_count"] == 18
    assert report["feature_row_count"] == 1
    assert report["status"] == "VALIDATED_SCHEMA_AND_FEATURES_ONLY"


def test_validate_pair_rejects_incomplete_result_round_coverage():
    f = {"id": 93366, "status": "completed", "scheduled_rounds": 5,
         "fighter_a": {"id": 177, "name": "A"}, "fighter_b": {"id": 111, "name": "B"},
         "result": {"method": "KO/TKO", "method_normalized": "ko_tko", "round": 2}}
    with pytest.raises(ValueError, match="does not match result round"):
        validate_pair(f, SAMPLE_ROUNDS, "2026-12-15T14:20:00Z")
