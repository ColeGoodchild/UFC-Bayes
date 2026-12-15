"""Strict provider-neutral boundary for incoming MMA observations.

No vendor payload is assumed here. A future Sportradar adapter must map its
verified response schema into this canonical envelope before ingestion.
"""
from __future__ import annotations
from datetime import datetime, timezone
import math

ALLOWED_KINDS = {"cumulative", "event", "status"}
ALLOWED_SCOPES = {"round"}
ALLOWED_METRICS = {
    "knockdowns", "sig_str_landed", "sig_str_attempted",
    "total_str_landed", "total_str_attempted", "td_landed",
    "td_attempted", "sub_attempts", "control_seconds",
}


def _timestamp(value: str, field: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} must be ISO-8601") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{field} must include a timezone")
    return parsed.astimezone(timezone.utc)


def validate_canonical_envelope(envelope: dict) -> dict:
    """Validate and return a normalized copy; never guesses missing fields."""
    if not isinstance(envelope, dict):
        raise ValueError("envelope must be an object")
    provider = str(envelope.get("provider", "")).strip()
    if not provider:
        raise ValueError("provider is required")
    captured = _timestamp(envelope.get("captured_at"), "captured_at")
    rows = envelope.get("observations")
    if not isinstance(rows, list):
        raise ValueError("observations must be a list")
    normalized = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"observations[{index}] must be an object")
        required = ("provider_fight_id", "round_number", "elapsed_seconds", "kind", "metric", "value")
        missing = [key for key in required if key not in row]
        if missing:
            raise ValueError(f"observations[{index}] missing fields: {missing}")
        fight_id = str(row["provider_fight_id"]).strip()
        fighter = str(row.get("fighter", "")).strip()
        if not fight_id or not fighter:
            raise ValueError(f"observations[{index}] requires provider_fight_id and fighter")
        kind, metric = str(row["kind"]), str(row["metric"])
        if kind not in ALLOWED_KINDS:
            raise ValueError(f"unsupported observation kind: {kind}")
        if kind == "cumulative":
            if row.get("scope") not in ALLOWED_SCOPES:
                raise ValueError("cumulative stats require explicit scope='round'")
            if metric not in ALLOWED_METRICS:
                raise ValueError(f"unsupported round metric: {metric}")
            if row.get("round_complete") is not True:
                raise ValueError("round aggregates are accepted only after round_complete=true")
        rnd, elapsed = int(row["round_number"]), int(row["elapsed_seconds"])
        value = float(row["value"])
        if rnd < 1 or elapsed < 0 or not math.isfinite(value) or value < 0:
            raise ValueError(f"observations[{index}] has invalid clock or value")
        source_at = row.get("source_event_at")
        if source_at is not None and _timestamp(source_at, "source_event_at") > captured:
            raise ValueError("source_event_at cannot be later than captured_at")
        normalized.append({**row, "provider_fight_id": fight_id, "fighter": fighter,
                           "round_number": rnd, "elapsed_seconds": elapsed,
                           "kind": kind, "metric": metric, "value": value,
                           "scope": row.get("scope", "round")})
    return {**envelope, "provider": provider, "captured_at": captured.isoformat(),
            "observations": normalized}
