# Phase 12 — UFCalendar free-tier REST integration

## What is supported on the free key

UFCalendar's current documentation advertises 100 requests/month on Free, no card, and all REST endpoints available on Hobby. Relevant REST endpoints include:

- `GET /usage` — current plan and remaining request quota.
- `GET /events?org=ufc&status=upcoming&limit=10` — upcoming UFC cards.
- `GET /events/{idOrSlug}` — full event card and fight identifiers.
- `GET /fights/{id}/rounds` — settled per-round statistics.
- `GET /fights/{id}/stats` — settled per-fight totals.
- `GET /coverage?org=ufc` — actual historical statistics/round coverage.

The live fight-night snapshot/WebSocket, live timeline, odds movement history, and webhooks require Pro or Business according to the current API reference. The free REST integration must not be described as live in-fight coverage.

Documentation checked 2026-12-14:
- https://www.ufcalendar.com/developers
- https://api.ufcalendar.com/docs

## Implementation

- `src/ufc_predictor/providers/ufcalendar.py`: minimal HTTPS-only REST client, bearer auth, bounded timeout, JSON envelope validation, no key logging, and convenience methods.
- `scripts/ufcalendar_probe.py`: zero-request default. `--execute` opts into exactly two authenticated GETs (`/usage`, upcoming UFC events). Optional `--event-id` and `--fight-id` each add one request for event detail and round stats respectively.
- Probe artifacts are saved to `data/provider/ufcalendar/` and explicitly labeled as provider API responses, not live observations.
- No WebSocket client, polling loop, automatic background job, or sportsbook request is included.

## Windows PowerShell quickstart

Set the key in the current PowerShell session without sharing it in chat:

```powershell
$env:UFCALENDAR_API_KEY = Read-Host "UFCalendar API key"
$env:PYTHONPATH = "src"
python scripts/ufcalendar_probe.py
```

The first command above only prints offline instructions. To spend two API requests:

```powershell
python scripts/ufcalendar_probe.py --execute
```

After inspecting the upcoming-event artifact, inspect one card and a completed fight's round statistics. Each optional identifier adds one API request:

```powershell
python scripts/ufcalendar_probe.py --execute --event-id "EVENT_ID_OR_SLUG"
python scripts/ufcalendar_probe.py --execute --fight-id "COMPLETED_FIGHT_ID"
```

Do not run repeated probes casually: Free is limited to 100 requests/month. The API usage endpoint itself consumes a request.

## Important modeling caveat

`GET /fights/{id}/rounds` returns settled, retrospective round aggregates. These are useful for historical feature validation and cross-checking our round-state feature mapping. They are not a timestamped live stream and cannot be inserted into prospective live replay as if they were available during the fight. Free-tier access does not unlock the live WebSocket.

The actual response schema has not yet been captured using this user's key. The integration deliberately saves the raw JSON envelope first. A canonical round-stat adapter should be finalized only after reviewing an actual response and checking corner/fighter identity, field semantics, round aggregation, and `meta.quality`.

## Security and authorization

- API key is read only from `UFCALENDAR_API_KEY`.
- Never paste the key into source code, command-line arguments, artifacts, or chat.
- The client never logs request headers or the key.
- No API request was made while building this phase; the key was not available in this runtime.
- No live signals, market comparisons, sportsbook calls, or bets are generated.

## Validation

Offline unit tests use a mocked HTTP opener and synthetic responses. No external network or quota is consumed by tests.
