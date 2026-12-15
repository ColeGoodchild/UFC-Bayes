# Phase 13 — UFCalendar completed-round schema adapter

This patch adds a strict adapter for the actual UFCalendar round-stat response uploaded for fight `93366` (Charles Oliveira vs Diego Lopes).

## Apply
Extract this patch into the root of the existing `ufc-fight-predictor` repository, preserving paths. It adds `src/ufc_predictor/providers/ufcalendar_rounds.py` and `tests/test_ufcalendar_rounds.py`.

## What it does
- Maps nine observed UFCalendar metrics to the existing canonical round-state schema.
- Maps provider fighter IDs to canonical A/B using explicit IDs and verifies corner identity.
- Requires a completed-fight status before marking round aggregates complete.
- Requires both fighters for every included round, unique fighter-round rows, and matching elapsed duration.
- Computes elapsed round duration from distance + clinch + ground time; control time is not added because it overlaps positional time.
- Rejects missing, malformed, negative, non-finite, duplicate, or mismatched data.
- Deliberately omits `source_event_at`: the observed provider response has no per-stat event timestamp. `captured_at` is the local import time, not the time at which the statistics became available during the fight.

## Scope and caveats
This is a historical completed-round adapter, not a live feed. The current sample is a one-round KO/TKO, so it proves schema compatibility for one completed round only. It does not establish full-card coverage, round-2+ consistency, or timestamp-valid live replay. No API calls are made by this patch or its tests.

## Test
From the repository root:

```powershell
$env:PYTHONPATH = "src"
python -m pytest tests/test_ufcalendar_rounds.py -q
```

The test reads the sanitized uploaded sample only; no credentials or network access are required.
