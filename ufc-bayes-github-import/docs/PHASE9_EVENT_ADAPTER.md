# Phase 9 — canonical observations and completed-round inference bridge

## What changed

- Added a strict provider-neutral envelope validator. A future vendor adapter must map verified provider fields into this schema; this is not a Sportradar-specific adapter.
- Added explicit `scope='round'` and `round_complete=true` requirements for cumulative fight statistics. Fight-total counters and partial-round aggregates are rejected rather than guessed or double-counted.
- Extended the append-only live store with persisted scope/completion metadata and a migration for existing local databases.
- Normalized availability timestamps to UTC before as-of SQL filtering. Source event timestamps later than local availability are rejected.
- Added a strict round-state feature adapter that requires both fighters and all nine source metrics for every completed round up to the requested round. It rebuilds the exact 12 Phase 2 model features using only data available through that round.
- Added `scripts/create_round_state_snapshot.py`, which writes a model-input snapshot from the local replay store.
- Added `scripts/evaluate_particle_market.py`, which compares the particle posterior with a supplied two-way price and optionally rejects stale quotes.
- Restored the prospective paper ledger module used by the Phase 7 signal CLI, including immutable signals, closing quotes, outcomes, CLV and edge-bucket reporting.

## End-to-end local workflow

1. Convert a provider payload to the canonical JSON envelope documented by `validate_canonical_envelope`.
2. Ingest without network access: `python scripts/replay_live_stream.py --db data/live_stream/live_stream.sqlite3 ingest --input capture.json`.
3. Build a completed-round feature snapshot with `scripts/create_round_state_snapshot.py`.
4. Run the Phase 8 particle posterior with `scripts/predict_round_particles.py`.
5. Compare against odds with `scripts/evaluate_particle_market.py`.
6. When event metadata, a valid event start, model hash and a genuine quote are present, `scripts/create_research_signal.py` can append a paper-only signal to the prospective ledger.

## Semantics and limitations

- `available_at` is local receipt/availability time and governs as-of replay. `source_event_at` is the provider's event timestamp and is retained separately.
- Current state features are calculated from per-round aggregates. Each round's cumulative snapshot is rebuilt from all completed per-round rows through that round; the Phase 8 model is then evaluated from the frozen pre-fight prior. Do not feed successive cumulative snapshots to a sequential likelihood accumulator.
- All nine metrics must be present for both fighters for every round through the target round. Missing observations are missing, not zero.
- The adapter assumes provider values are round-scoped counts/seconds. A provider-specific mapping must establish that semantic before emitting `scope='round'`.
- No Sportradar endpoint, credential, network request, or paid API access was used. Provider schema compatibility remains unverified.
- The particle interval is an approximation and is not yet empirically calibrated. A positive conservative-EV flag is a research candidate, not a recommendation or evidence of profitability.
- No real-money execution is included.

## Example fixture status

A synthetic, explicitly labeled fixture was run through ingest → as-of replay → feature construction → particle posterior → market comparison. This proves local interface compatibility only; it is not historical/provider data and does not count as a model backtest.
