# Phase 7 — Reconstructed live replay and signal integration

This phase restores a minimal, independently tested live-data foundation in the cumulative project and connects market evaluation to the append-only prospective ledger.

## Components

- `src/ufc_predictor/live/stream_store.py`: append-only SQLite batches and observations; records local `available_at` separately from source event time; replays only observations available by the requested cutoff.
- `src/ufc_predictor/markets/mispricing.py`: pure two-way market comparison, no-vig probabilities, model edge, point EV, conservative EV, and optional quote-age rejection.
- `scripts/replay_live_stream.py`: ingest a captured provider-neutral envelope, replay a fight as-of a timestamp, or inspect store counts.
- `scripts/create_research_signal.py`: evaluates a frozen model probability against supplied two-way decimal odds and writes only conservative-positive paper candidates to `ProspectiveLedger`.

## Safety and provenance

No provider API calls are made. No credentials are read. The adapter accepts captured JSON only. The store is append-only and as-of replay uses local availability time, not source timestamps, to prevent future-information leakage. No synthetic data is presented as real provider data. No betting execution is implemented.

## Signal input

The JSON passed to `create_research_signal.py` must include event/fight identity, fighter labels, timezone-aware signal and scheduled event timestamps, model version and SHA256, fighter-A model probability and lower/upper uncertainty bounds, book name, and both decimal prices. The command records a signal only if its conservative EV is positive and its edge meets `--min-edge-pp`.

## Limitations

This is a provider-neutral ingestion contract, not a verified Sportradar response adapter. Sportradar entitlement and response schema remain unverified until the user obtains API access. Fight observations currently support generic cumulative/event/status records; no continuous live feed is simulated. Closing quote and outcome capture still require actual timestamped observations.
