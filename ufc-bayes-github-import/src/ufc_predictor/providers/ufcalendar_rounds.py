"""Map verified UFCalendar completed-fight round stats into canonical observations.

This adapter handles the observed REST payload shape only. It does not infer
live timestamps, partial-round state, or missing statistics.
"""
from __future__ import annotations
from datetime import datetime
import math
from typing import Any

# UFCalendar field -> canonical model metric.
FIELD_MAP = {
    "knockdowns": "knockdowns",
    "sig_strikes_landed": "sig_str_landed",
    "sig_strikes_attempted": "sig_str_attempted",
    "total_strikes_landed": "total_str_landed",
    "total_strikes_attempted": "total_str_attempted",
    "takedowns_landed": "td_landed",
    "takedowns_attempted": "td_attempted",
    "submission_attempts": "sub_attempts",
    "control_time_sec": "control_seconds",
}
DURATION_FIELDS = ("distance_time_sec", "clinch_time_sec", "ground_time_sec")


class UFCalendarSchemaError(ValueError):
    """The provider response is incomplete or inconsistent with the verified schema."""


def _iso_aware(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise UFCalendarSchemaError("captured_at must be an ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise UFCalendarSchemaError("captured_at must be ISO-8601") from exc
    if parsed.tzinfo is None:
        raise UFCalendarSchemaError("captured_at must include a timezone")
    return parsed.isoformat()


def _number(row: dict, field: str) -> float:
    if field not in row or isinstance(row[field], bool):
        raise UFCalendarSchemaError(f"missing or invalid {field}")
    try:
        value = float(row[field])
    except (TypeError, ValueError) as exc:
        raise UFCalendarSchemaError(f"missing or invalid {field}") from exc
    if not math.isfinite(value) or value < 0:
        raise UFCalendarSchemaError(f"{field} must be finite and non-negative")
    return value


def adapt_completed_fight_rounds(
    rounds_payload: dict[str, Any], *, fight_id: str | int,
    fighter_a_id: str | int, fighter_b_id: str | int,
    fight_status: str, captured_at: str,
) -> dict:
    """Return a canonical envelope for a completed fight's round aggregates.

    `captured_at` is the local retrieval/import timestamp. UFCalendar's observed
    round-stat response contains no per-stat source timestamp, so source_event_at
    is deliberately omitted. `fight_status='completed'` is required before rows
    can be marked round_complete for the existing Bayesian feature builder.
    """
    if str(fight_id).strip() == "":
        raise UFCalendarSchemaError("fight_id is required")
    if str(fighter_a_id) == str(fighter_b_id):
        raise UFCalendarSchemaError("fighter IDs must be distinct")
    if fight_status != "completed":
        raise UFCalendarSchemaError("only completed fights can produce round_complete observations")
    captured = _iso_aware(captured_at)
    if not isinstance(rounds_payload, dict) or not isinstance(rounds_payload.get("data"), list):
        raise UFCalendarSchemaError("rounds payload must contain a data list")
    meta = rounds_payload.get("meta") or {}
    if str(meta.get("fight_id", "")) != str(fight_id):
        raise UFCalendarSchemaError("rounds payload fight_id does not match requested fight_id")

    expected = {str(fighter_a_id): "A", str(fighter_b_id): "B"}
    seen: set[tuple[int, str]] = set()
    staged = []
    for index, row in enumerate(rounds_payload["data"]):
        if not isinstance(row, dict):
            raise UFCalendarSchemaError(f"data[{index}] must be an object")
        fid = str(row.get("fighter_id", ""))
        if fid not in expected:
            raise UFCalendarSchemaError(f"data[{index}] contains an unknown fighter_id")
        corner = expected[fid]
        if str(row.get("corner", "")).lower() != corner.lower():
            raise UFCalendarSchemaError(f"fighter {fid} corner does not match A/B identity mapping")
        rnd = row.get("round_number")
        if isinstance(rnd, bool) or not isinstance(rnd, int) or rnd < 1:
            raise UFCalendarSchemaError(f"data[{index}] has invalid round_number")
        if "round" in row and int(row["round"]) != rnd:
            raise UFCalendarSchemaError(f"data[{index}] round and round_number disagree")
        key = (rnd, fid)
        if key in seen:
            raise UFCalendarSchemaError(f"duplicate stats row for fighter {fid} round {rnd}")
        seen.add(key)
        elapsed_parts = [_number(row, f) for f in DURATION_FIELDS]
        elapsed = int(sum(elapsed_parts))
        if elapsed <= 0 or abs(sum(elapsed_parts) - elapsed) > 1e-9:
            raise UFCalendarSchemaError(f"data[{index}] has invalid elapsed round duration")
        metrics = {canonical: _number(row, source) for source, canonical in FIELD_MAP.items()}
        staged.append((rnd, fid, corner, elapsed, metrics))

    if not staged:
        raise UFCalendarSchemaError("no round-stat rows found")
    rounds = sorted({r[0] for r in staged})
    for rnd in rounds:
        pair = [r for r in staged if r[0] == rnd]
        if {r[1] for r in pair} != set(expected):
            raise UFCalendarSchemaError(f"round {rnd} must contain exactly both mapped fighters")
        if len({r[3] for r in pair}) != 1:
            raise UFCalendarSchemaError(f"fighter elapsed durations disagree in round {rnd}")

    observations = []
    for rnd, fid, corner, elapsed, metrics in sorted(staged, key=lambda x: (x[0], x[2])):
        for metric, value in metrics.items():
            observations.append({
                "provider_fight_id": str(fight_id), "round_number": rnd,
                "elapsed_seconds": elapsed, "fighter": corner,
                "kind": "cumulative", "metric": metric, "value": value,
                "scope": "round", "round_complete": True,
            })
    return {
        "provider": "ufcalendar", "captured_at": captured,
        "provenance": "completed_fight_round_aggregates_imported_from_provider_api",
        "timestamp_semantics": "captured_at_is_local_import_time_source_event_at_unavailable",
        "observations": observations,
    }
