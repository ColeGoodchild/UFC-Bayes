"""Strict, provider-neutral two-way moneyline quote contract (paper research only)."""
from __future__ import annotations
from datetime import datetime, timezone
import math


def _utc(value: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be an ISO-8601 timestamp")
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} must be ISO-8601") from exc
    if dt.tzinfo is None:
        raise ValueError(f"{field} must include a timezone")
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def validate_quote(q: dict, *, expected_event_id: str | None = None,
                   available_at: str | None = None,
                   max_age_seconds: float | None = None) -> dict:
    """Validate one complete, mapped two-way decimal moneyline quote.

    This validates a normalized envelope, not a sportsbook/provider payload.
    It never infers fighter order or event identity.
    """
    if not isinstance(q, dict):
        raise ValueError("quote must be an object")
    required = ("quote_id", "source", "event_id", "bookmaker", "fighter_a", "fighter_b",
                "odds_a", "odds_b", "observed_at", "status")
    missing = [k for k in required if q.get(k) is None or q.get(k) == ""]
    if missing:
        raise ValueError(f"quote missing required fields: {missing}")
    if str(q["fighter_a"]).strip() == str(q["fighter_b"]).strip():
        raise ValueError("fighter identities must be distinct")
    if expected_event_id is not None and str(q["event_id"]) != str(expected_event_id):
        raise ValueError("quote event_id does not match expected event")
    if str(q["status"]).lower() not in {"active", "open"}:
        raise ValueError("quote is not an active/open market")
    a, b = float(q["odds_a"]), float(q["odds_b"])
    if not math.isfinite(a) or not math.isfinite(b) or a <= 1 or b <= 1:
        raise ValueError("decimal odds must be finite and greater than 1")
    observed = _utc(q["observed_at"], "observed_at")
    received = _utc(q.get("received_at") or available_at or observed, "received_at")
    obs_dt = datetime.fromisoformat(observed.replace("Z", "+00:00"))
    recv_dt = datetime.fromisoformat(received.replace("Z", "+00:00"))
    if obs_dt > recv_dt:
        raise ValueError("observed_at cannot be later than received_at")
    age = (recv_dt - obs_dt).total_seconds()
    if max_age_seconds is not None and (age < 0 or age > max_age_seconds):
        raise ValueError("quote is future-dated or stale")
    out = dict(q)
    out.update({"quote_id": str(q["quote_id"]), "source": str(q["source"]),
                "event_id": str(q["event_id"]), "bookmaker": str(q["bookmaker"]),
                "fighter_a": str(q["fighter_a"]), "fighter_b": str(q["fighter_b"]),
                "odds_a": a, "odds_b": b, "observed_at": observed,
                "received_at": received, "age_seconds": age})
    if q.get("correction_of_quote_id"):
        out["correction_of_quote_id"] = str(q["correction_of_quote_id"])
    return out
