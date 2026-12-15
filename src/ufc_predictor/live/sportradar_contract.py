"""Sportradar MMA integration boundary; intentionally no HTTP client.

Sportradar's public MMA docs describe v2 REST JSON feeds and live-summary
round statistics, but payload/coverage details must be verified against the
customer's actual entitlement and a captured response before enabling a
vendor-specific parser. This module therefore requires an explicit mapping
from a verified payload into the canonical observation envelope.
"""
from __future__ import annotations
from .provider_adapter import validate_canonical_envelope


def adapt_verified_mapping(payload: dict, *, mapping: dict, captured_at: str,
                           fight_id: str, fighter_ids: dict[str, str],
                           fixture: bool = True) -> dict:
    """Map explicitly selected scalar paths; no guessed vendor paths.

    mapping keys: round_number, elapsed_seconds, rows. Each rows entry has
    fighter_key, metric, value_key, plus optional source_event_at_key,
    source_event_id_key. `fighter_ids` maps provider competitor IDs to the
    project's stable fighter IDs. Callers must supply this mapping only after
    reviewing the exact feed/schema version in use.
    """
    if not isinstance(payload, dict) or not isinstance(mapping, dict):
        raise ValueError("payload and mapping must be objects")
    if not fight_id or not fighter_ids or len(set(fighter_ids.values())) != len(fighter_ids):
        raise ValueError("fight_id and an unambiguous provider-to-project fighter map are required")
    rows_cfg = mapping.get("rows")
    if not isinstance(rows_cfg, list) or not rows_cfg:
        raise ValueError("mapping.rows must be a non-empty explicit list")
    def get_path(obj, path):
        cur = obj
        for part in path.split("."):
            if not isinstance(cur, dict) or part not in cur:
                raise ValueError(f"mapped payload path not found: {path}")
            cur = cur[part]
        return cur
    round_number = int(get_path(payload, mapping["round_number"]))
    elapsed = int(get_path(payload, mapping["elapsed_seconds"]))
    observations = []
    for spec in rows_cfg:
        provider_fighter = str(get_path(payload, spec["fighter_key"]))
        if provider_fighter not in fighter_ids:
            raise ValueError(f"unmapped provider fighter ID: {provider_fighter}")
        row = {"provider_fight_id": str(fight_id), "round_number": round_number,
               "elapsed_seconds": elapsed, "fighter": fighter_ids[provider_fighter],
               "kind": "cumulative", "metric": spec["metric"],
               "value": get_path(payload, spec["value_key"]),
               "scope": "round", "round_complete": True}
        if spec.get("source_event_at_key"):
            row["source_event_at"] = get_path(payload, spec["source_event_at_key"])
        if spec.get("source_event_id_key"):
            row["source_event_id"] = str(get_path(payload, spec["source_event_id_key"]))
        observations.append(row)
    envelope = {"provider": "sportradar_mma_v2_mapped", "captured_at": captured_at,
                "observations": observations, "provenance": "fixture" if fixture else "unverified_mapping"}
    return validate_canonical_envelope(envelope)


def require_live_signal_eligibility(envelope: dict, *, entitlement_verified: bool = False,
                                    operator_authorized: bool = False) -> None:
    """Fail closed: fixtures and unverified mappings can never back signals."""
    if envelope.get("provenance") != "live_verified":
        raise ValueError("only live_verified provider payloads may be considered for signal generation")
    if not entitlement_verified:
        raise ValueError("provider entitlement has not been verified")
    if not operator_authorized:
        raise ValueError("explicit operator authorization is required")
