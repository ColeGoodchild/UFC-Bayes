# Phase 14 — UFCalendar historical ingestion

## Scope

This phase joins a saved UFCalendar fight-search response to a saved completed-fight round-stat response, validates the fight and fighter IDs through the Phase 13 adapter, then builds round-state features with the existing Phase 9 feature builder.

## Offline operation

The script is offline by default and makes no API requests. It consumes JSON already downloaded by the user. It writes a canonical observation envelope and a feature CSV. It does not train or evaluate a model.

```powershell
$env:PYTHONPATH = "src"
python scripts/ingest_ufcalendar_historical.py `
  --fight-json data/provider/ufcalendar/historical_fight.json `
  --rounds-json data/provider/ufcalendar/fight_93366_rounds.json
```

## Verified sample

Fight 93366, Charles Oliveira vs Diego Lopes, has one completed round. The round response contains one row per fighter, with stable provider fighter IDs and A/B corner labels. The adapter maps nine metrics per fighter, resulting in 18 canonical observations and one 12-feature row.

## Limitations

- One fight / one round is a schema smoke test, not a statistically meaningful evaluation.
- The sample ended by KO/TKO in round one; it does not validate round 2–5 data.
- UFCalendar's observed payload has no per-stat source event timestamp. `captured_at` is the local retrieval/import time only.
- No historical model score, calibration result, ROI, or CLV claim is made.
- Do not use this data for timestamp-valid live replay.

## Next data collection

Collect a small, deliberately selected sample of completed fights: at least one 3-round decision, one 5-round decision, and one fight ending in rounds 2–3. Retrieve each fight's round endpoint once, preserve the raw response, and rerun this offline ingestion. Check consistency of round durations, corner identity, stat availability, and feature output before scaling collection.
