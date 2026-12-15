#!/usr/bin/env python3
"""Explicitly opt-in, two-request UFCalendar free-tier connectivity probe.

Default mode is offline and performs zero requests. With --execute, requests
GET /usage and GET /events?org=ufc&status=upcoming&limit=10, then writes the
sanitized provider responses (no credential) to a timestamped JSON artifact.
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="make exactly two authenticated GET requests")
    parser.add_argument("--output-dir", default="data/provider/ufcalendar")
    parser.add_argument("--event-id", help="optional event ID/slug to inspect (adds one request)")
    parser.add_argument("--fight-id", help="optional fight ID; fetches its round stats (adds one request)")
    args = parser.parse_args()
    if not args.execute:
        print("OFFLINE: no API requests made. Re-run with --execute to make exactly two GET requests.")
        print("Required local environment variable: UFCALENDAR_API_KEY")
        return 0
    try:
        client = UFCalendarClient()
        usage = client.usage()
        events = client.upcoming_ufc_events(limit=10)
        event_detail = client.event(args.event_id) if args.event_id else None
        round_stats = client.fight_rounds(args.fight_id) if args.fight_id else None
    except (ValueError, UFCalendarError) as exc:
        print(f"UFCalendar probe failed: {exc}", file=sys.stderr)
        return 2
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact = {
        "provider": "ufcalendar", "captured_at": datetime.now(timezone.utc).isoformat(),
        "provenance": "provider_api_response_not_live_fight_observations",
        "requests_made": 2 + int(event_detail is not None) + int(round_stats is not None),
        "usage": {"data": usage.data, "meta": usage.meta,
                  "rate_limit_remaining": usage.headers.get("x-ratelimit-remaining"),
                  "rate_limit_limit": usage.headers.get("x-ratelimit-limit")},
        "upcoming_events": {"data": events.data, "meta": events.meta},
        "event_detail": ({"data": event_detail.data, "meta": event_detail.meta} if event_detail else None),
        "fight_round_stats": ({"data": round_stats.data, "meta": round_stats.meta} if round_stats else None),
    }
    path = out_dir / f"probe_{stamp}.json"
    path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False), encoding="utf-8")
    rows = events.data if isinstance(events.data, list) else []
    print(f"Authenticated successfully. Saved: {path.relative_to(ROOT)}")
    print(f"Upcoming UFC event rows: {len(rows)}")
    if isinstance(usage.data, dict):
        print("Usage fields:", ", ".join(sorted(usage.data.keys())))
    if event_detail is not None: print("Fetched event detail for:", args.event_id)
    if round_stats is not None: print("Fetched round statistics for fight:", args.fight_id)
    print("No live-feed subscription or sportsbook request was made.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
