#!/usr/bin/env python3
"""Collect and validate a small, stratified UFCalendar historical sample.

Safe by default: without --execute, performs no API requests. The live mode
makes one fight-search request and at most five round-stat requests. Raw
responses are preserved so validation can be repeated offline.
"""
from __future__ import annotations
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ufc_predictor.providers.ufcalendar import UFCalendarClient, UFCalendarError
from ufc_predictor.providers.ufcalendar_rounds import adapt_completed_fight_rounds
from ufc_predictor.live.round_state_adapter import build_round_state_features


def read_json(path: Path):
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def fight_method(fight: dict) -> str:
    result = fight.get("result") or {}
    return str(result.get("method_normalized") or result.get("method") or "").lower().replace(" ", "_")


def sample_strata(fight: dict) -> set[str]:
    """Return the structural strata a completed fight can represent."""
    if fight.get("status") != "completed":
        return set()
    result = fight.get("result") or {}
    method = fight_method(fight)
    scheduled = int(fight.get("scheduled_rounds") or 0)
    finish_round = result.get("round")
    tags: set[str] = set()
    if "decision" in method and scheduled == 3:
        tags.add("three_round_decision")
    if "decision" in method and scheduled == 5:
        tags.add("five_round_decision")
    if "decision" not in method and finish_round == 2:
        tags.add("round_2_finish")
    if "decision" not in method and finish_round == 3:
        tags.add("round_3_finish")
    if "decision" not in method and finish_round in (4, 5):
        tags.add("late_finish")
    return tags


def choose_fights(fights: list[dict], max_fights: int = 5) -> tuple[list[dict], dict[str, str]]:
    """Greedy deterministic coverage; each fight is fetched at most once."""
    priorities = ["three_round_decision", "five_round_decision", "round_2_finish", "round_3_finish", "late_finish"]
    selected: list[dict] = []
    covered: dict[str, str] = {}
    used: set[str] = set()
    for stratum in priorities:
        if len(selected) >= max_fights:
            break
        for fight in fights:
            fid = str(fight.get("id", ""))
            if not fid or fid in used or stratum not in sample_strata(fight):
                continue
            selected.append(fight)
            used.add(fid)
            covered[stratum] = fid
            break
    return selected, covered


def validate_pair(fight: dict, rounds_payload: dict, captured_at: str) -> dict:
    a, b = fight["fighter_a"], fight["fighter_b"]
    canonical = adapt_completed_fight_rounds(
        rounds_payload, fight_id=fight["id"], fighter_a_id=a["id"],
        fighter_b_id=b["id"], fight_status=fight["status"], captured_at=captured_at,
    )
    observations = canonical["observations"]
    round_numbers = sorted({int(x["round_number"]) for x in observations})
    if not round_numbers:
        raise ValueError("adapter produced no completed rounds")
    if round_numbers != list(range(1, max(round_numbers) + 1)):
        raise ValueError(f"non-contiguous round sequence: {round_numbers}")
    features = []
    for rnd in round_numbers:
        row = build_round_state_features(observations, "A", "B", rnd)
        features.append({"round_number": rnd, **row})
    result = fight.get("result") or {}
    method = fight_method(fight)
    expected_rounds = int(result.get("round") or fight.get("scheduled_rounds") or 0)
    if "decision" in method and max(round_numbers) != int(fight.get("scheduled_rounds") or max(round_numbers)):
        raise ValueError("decision fight round-stat coverage does not match scheduled rounds")
    if "decision" not in method and expected_rounds and max(round_numbers) != expected_rounds:
        raise ValueError("finish fight round-stat coverage does not match result round")
    return {
        "fight_id": str(fight["id"]),
        "fighter_a": a.get("name"), "fighter_b": b.get("name"),
        "scheduled_rounds": fight.get("scheduled_rounds"),
        "result_method": result.get("method"), "result_round": result.get("round"),
        "rounds_observed": round_numbers,
        "round_count": len(round_numbers),
        "observation_count": len(observations),
        "feature_row_count": len(features),
        "metrics_per_fighter_round": 9,
        "strata": sorted(sample_strata(fight)),
        "source_event_timestamps_available": False,
        "status": "VALIDATED_SCHEMA_AND_FEATURES_ONLY",
        "features": features,
    }


def validate_directory(sample_dir: Path) -> dict:
    search_path = sample_dir / "fight_search.json"
    search_payload = read_json(search_path)
    fights = {str(x["id"]): x for x in search_payload.get("data", []) if isinstance(x, dict) and "id" in x}
    reports = []
    errors = []
    round_files = sorted(sample_dir.glob("rounds_*.json"))
    if not round_files:
        errors.append({"fight_id": None, "error": "no rounds_*.json files found"})
    for rounds_path in round_files:
        fid = rounds_path.stem.removeprefix("rounds_")
        fight_path = sample_dir / f"fight_{fid}.json"
        try:
            fight_payload = read_json(fight_path)
            fight = fight_payload.get("data")
            if isinstance(fight, list):
                fight = fight[0] if len(fight) == 1 else None
            if not isinstance(fight, dict):
                fight = fights.get(fid)
            if not isinstance(fight, dict):
                raise ValueError("matching fight metadata not found")
            captured = datetime.now(timezone.utc).isoformat()
            reports.append(validate_pair(fight, read_json(rounds_path), captured))
        except Exception as exc:
            errors.append({"fight_id": fid, "error": str(exc)})
    expected = {"three_round_decision", "five_round_decision", "round_2_finish", "round_3_finish", "late_finish"}
    observed = {tag for report in reports for tag in report["strata"]}
    return {
        "provider": "ufcalendar", "created_at": datetime.now(timezone.utc).isoformat(),
        "mode": "OFFLINE_VALIDATION", "fights_validated": len(reports),
        "fights_failed": len(errors), "strata_covered": sorted(observed),
        "strata_missing": sorted(expected - observed), "reports": reports, "errors": errors,
        "limitations": [
            "Schema and feature-construction validation only; not a model-performance evaluation.",
            "captured_at is local validation time; provider source-event timestamps were absent.",
            "Historical aggregates cannot establish second-by-second/live-feed validity.",
        ],
    }


def collect(args) -> dict:
    client = UFCalendarClient()
    search = client.get("/fights/search", {"org": "ufc", "main_events_only": "false", "limit": args.search_limit})
    if not isinstance(search.data, list):
        raise ValueError("fight search did not return a data list")
    selected, covered = choose_fights(search.data, args.max_round_requests)
    out = Path(args.output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "fight_search.json").write_text(json.dumps(search.raw, indent=2), encoding="utf-8")
    captured = datetime.now(timezone.utc).isoformat()
    downloaded = []
    for fight in selected:
        fid = str(fight["id"])
        rounds = client.fight_rounds(fid)
        (out / f"fight_{fid}.json").write_text(json.dumps({"data": [fight]}, indent=2), encoding="utf-8")
        (out / f"rounds_{fid}.json").write_text(json.dumps(rounds.raw, indent=2), encoding="utf-8")
        try:
            report = validate_pair(fight, rounds.raw, captured)
            downloaded.append(report)
        except Exception as exc:
            downloaded.append({"fight_id": fid, "status": "VALIDATION_FAILED", "error": str(exc), "strata": sorted(sample_strata(fight))})
    expected = {"three_round_decision", "five_round_decision", "round_2_finish", "round_3_finish", "late_finish"}
    observed = {tag for report in downloaded for tag in report.get("strata", []) if report.get("status", "").startswith("VALIDATED")}
    manifest = {
        "provider": "ufcalendar", "created_at": captured, "mode": "OPT_IN_API_COLLECTION",
        "api_requests_made": 1 + len(selected), "search_results": len(search.data),
        "selected_fight_ids": [str(x["id"]) for x in selected], "strata_selection": covered,
        "strata_covered_and_validated": sorted(observed), "strata_missing": sorted(expected - observed),
        "fights": downloaded,
        "rate_limit_remaining": search.headers.get("x-ratelimit-remaining"),
        "limitations": ["Historical completed-round schema validation only; no model scoring.",
                        "No provider source-event timestamps were present in the observed round-stat payload.",
                        "A missing stratum means the search result page did not contain a qualifying fight."],
    }
    (out / "phase15_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="make one search plus up to five round-stat requests")
    mode.add_argument("--validate-only", action="store_true", help="validate already saved raw responses; zero API calls")
    p.add_argument("--output-dir", default="data/provider/ufcalendar/phase15_sample")
    p.add_argument("--search-limit", type=int, default=50)
    p.add_argument("--max-round-requests", type=int, default=5)
    args = p.parse_args()
    if not 1 <= args.search_limit <= 100 or not 1 <= args.max_round_requests <= 5:
        p.error("search-limit must be 1..100 and max-round-requests must be 1..5")
    try:
        if args.execute:
            result = collect(args)
        elif args.validate_only:
            result = validate_directory(Path(args.output_dir).expanduser().resolve())
            Path(args.output_dir).mkdir(parents=True, exist_ok=True)
            (Path(args.output_dir) / "phase15_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        else:
            print("OFFLINE: no requests made. Use --execute to collect up to six responses, or --validate-only to inspect saved files.")
            return 0
        print(json.dumps({k: v for k, v in result.items() if k not in {"reports", "fights"}}, indent=2))
        return 0 if not result.get("fights_failed", 0) else 2
    except (OSError, json.JSONDecodeError, ValueError, UFCalendarError) as exc:
        print(f"Phase 15 failed: {exc}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())
